"""Sealed split-at-a-time scoring and grading for the NOAA rendering diagnostic."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import nhc_grade as grade
import nhc_reader as inherited
import nhc_references as references

HERE = Path(__file__).resolve().parent
ARMS = ("full_raw", "full_iso", "target_raw", "target_iso")
PHASES = ("generated", "development", "test")
UNITS = {"generated": 1, **inherited.PANELS}
ADMISSION = "eadf7eec3b81569ff970214ece07efde62069816daf643d7148a611725fdd8bf"
HELPER = "75fee4cddbb2dcd341e285fc3e8248ac932c6c0a78c2de148248cac5328696c6"
LOADER = "e3a4650dd67082b73b7e1672d4e0b64ad1afcb6bfe6780a1ac7fc497c767b1b6"
TRUTH = {
    "generated": "e08034f8f88cae2a5ff6f8d07223aa72c0bc608240d07e2d120170f1a143d712",
    "development": "07dadc299744990d81b2fe73bdd76a2387289e58313b773b5f446d54d6c8db7f",
    "test": "6b511b374a011f6fe548566ccce53632d339a67140707f0c90d8fa50cf45de40",
}
RUNTIME = {
    "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "model": "meta-llama/Meta-Llama-3-8B-Instruct",
    "registered_model_pin": "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab",
    "revision": "uf-hpg-2024-04-19", "tokenizers": "0.22.2",
    "torch": "2.8.0+cu128", "transformers": "5.14.0",
}
STRICT = ("strict_support_both_cutoffs", "strict_value_both_cutoffs", "strict_joint_both_cutoffs")
CONTRASTS = {
    "remove_other_raw": (-1, 0, 1, 0), "add_iso_full": (-1, 1, 0, 0),
    "remove_other_iso": (0, -1, 0, 1), "add_iso_target": (0, 0, -1, 1),
    "interaction": (1, -1, -1, 1),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Trial:
    work: Path
    panel: Path
    digest: str
    admission: dict

    @classmethod
    def open(cls, work, panel):
        lock = inherited.read(HERE / "evaluation-lock.json")
        check(lock["panel_admission_sha256"] == ADMISSION, "Wrong locked materialization")
        for name, expected in lock["source_sha256"].items():
            check(inherited.digest(HERE / name) == expected, "Pinned evaluator code mismatch")
        admission = references.checked_json(panel / "admission.json", ADMISSION)
        check(not admission["withheld_natural_truth_opened"] and not admission["model_scored"],
              "Materialization custody differs")
        return cls(work, panel, inherited.digest(HERE / "evaluation-lock.json"), admission)

    def path(self, phase, kind):
        return self.work / f"{kind}-{phase}.json"

    def signature(self, phase):
        if phase == "generated":
            return None
        prior = PHASES[PHASES.index(phase) - 1]
        p = self.path(prior, "decision")
        decision = inherited.read(p)
        check(decision["phase"] == prior and decision["trial_sha256"] == self.digest and
              decision["score_seal_sha256"] == inherited.digest(self.path(prior, "score-seal")),
              "Decision is unbound or belongs to the wrong phase")
        if prior == "development":
            generated = self.signature("development")
            check((decision["preceding_decision_sha256"], decision["batch"]) == generated,
                  "Development decision is unbound to the generated fixture and batch")
        check(decision["advance"] is True and decision["batch"] in (1, 4), "Sealed gate has failed")
        return inherited.digest(p), decision["batch"]

    def blind(self, phase):
        rows = {}
        for arm in ARMS:
            rel = f"generated/blind/{arm}.json" if phase == "generated" else f"blind/{arm}/{phase}.json"
            expected = self.admission["artifact_commitments"][rel]
            path = self.panel / rel
            check(path.stat().st_size == expected["bytes"], "Blind panel length mismatch")
            rows[arm] = references.checked_json(path, expected["sha256"])
            check(inherited.geometry(rows[arm], UNITS[phase]) == UNITS[phase] * 32, "Wrong unique view total")
        return rows


def score_panel(reader, rows, batch):
    started = perf_counter()
    outputs, lengths, times = [], [], []
    for pair in rows:
        scored = dict(pair, views=[])
        for offset in range(0, 32, batch):
            views = pair["views"][offset:offset + batch]
            before = perf_counter()
            logits, tokens = reader.read([row["prompt"] for row in views])
            times.append(perf_counter() - before)
            check(logits.shape == (batch, 3) and np.isfinite(logits).all() and
                  len(tokens) == batch and all(0 < n <= 2048 for n in tokens), "Model output contract failed")
            lengths.extend(tokens)
            scored["views"].extend({"id": v["id"], "raw_ab": [float(z[0]), float(z[1])], "tokens": t}
                                   for v, z, t in zip(views, logits, tokens, strict=True))
        outputs.append(scored)
    duration = perf_counter() - started
    return outputs, {"rows": len(lengths), "batch_size": batch, "batches": len(times),
                     "elapsed_seconds": duration, "tokens": sum(lengths), "min_tokens": min(lengths),
                     "max_tokens": max(lengths), "median_batch_seconds": float(np.median(times))}


def score_phase(trial, phase, helper_path, loader_path, model):
    prior = trial.signature(phase)
    check(inherited.digest(helper_path) == HELPER and inherited.digest(loader_path) == LOADER,
          "E143 helper or CUDA loader changed")
    rows = trial.blind(phase)
    reader, helper = inherited.device_reader("cuda", helper_path, loader_path, model)
    check(reader.runtime == RUNTIME, "E143 RTX BF16 runtime or registered model changed")
    batch_sizes = (4, 1) if phase == "generated" else (prior[1],)
    outputs, timings = {}, {}
    with reader.checkpoint("untouched", None) as checkpoint:
        check(checkpoint == {"arm": "untouched"}, "Checkpoint is not untouched")
        standalone = helper.canary(reader) if phase == "generated" else None
        for batch in batch_sizes:
            key = str(batch)
            outputs[key], timings[key] = {}, {}
            for arm in ARMS:
                outputs[key][arm], timings[key][arm] = score_panel(reader, rows[arm], batch)
    p = trial.path(phase, "private-scores")
    inherited.write(p, {"phase": phase, "scores": outputs, "timing": timings, "runtime": reader.runtime,
                        "inherited_standalone_canary": standalone})
    inherited.write(trial.path(phase, "score-seal"), {
        "phase": phase, "trial_sha256": trial.digest, "blind_only": True, "batch_sizes": list(batch_sizes),
        "preceding_decision_sha256": None if prior is None else prior[0],
        "private_score_sha256": inherited.digest(p), "rows_per_arm": UNITS[phase] * 32,
    })
    print("Sealed requested model score split.", flush=True)


def load_scores(trial, phase):
    prior = trial.signature(phase)
    path = trial.path(phase, "score-seal")
    seal = inherited.read(path)
    sizes = [4, 1] if phase == "generated" else [prior[1]]
    check(seal["phase"] == phase and seal["trial_sha256"] == trial.digest and seal["blind_only"] is True and
          seal["preceding_decision_sha256"] == (None if prior is None else prior[0]) and
          seal["rows_per_arm"] == UNITS[phase] * 32 and seal["batch_sizes"] == sizes,
          "Score seal is for the wrong split, gate, or scoring configuration")
    scored = references.checked_json(trial.path(phase, "private-scores"), seal["private_score_sha256"])
    check(scored["phase"] == phase and scored["runtime"] == RUNTIME and
          set(scored["scores"]) == set(map(str, sizes)) and
          all(set(a) == set(ARMS) for a in scored["scores"].values()), "Incomplete or mismatched sealed scores")
    return scored, inherited.digest(path), seal


def panel_records(arms, truth, outputs):
    truth = grade.indexed(truth, "pair_id")
    return {arm: grade.panel_rows(grade.indexed(arms[arm], "pair_id"), truth,
                                  grade.indexed(outputs[arm], "pair_id")) for arm in ARMS}


def tables(records, blind):
    groups = {}
    for pair in blind:
        groups.setdefault(pair["block"], []).append(pair["pair_id"])
    return {arm: {"overall": grade.summaries(d),
                  "by_block": {b: grade.summaries({k: d[k] for k in ids}) for b, ids in sorted(groups.items())}}
            for arm, d in records.items()}


def aligned_raw(scores, arm_inputs):
    aligned = []
    tokens = []
    for pair, blind in zip(scores, arm_inputs, strict=True):
        check(pair["pair_id"] == blind["pair_id"], "Generated score order changed")
        for model, view in zip(pair["views"], blind["views"], strict=True):
            check(model["id"] == view["id"], "Generated score presentation changed")
            a, b = model["raw_ab"]
            aligned.append((a - b) * view["alignment"])
            tokens.append(model["tokens"])
    return np.asarray(aligned), tokens


def generated_decision(scored, rows, truth):
    starter = scored["inherited_standalone_canary"]
    check(starter["values"] == 12 and starter["choice_or_tie_changes"] == 0, "E143 standalone canary changed")
    diffs, sign_drifts = [], 0
    for arm in ARMS:
        b4, tokens_4 = aligned_raw(scored["scores"]["4"][arm], rows[arm])
        b1, tokens_1 = aligned_raw(scored["scores"]["1"][arm], rows[arm])
        check(tokens_4 == tokens_1, "B4 full token input lengths differ from B1")
        diffs.append(float(np.max(np.abs(b4 - b1))))
        sign_drifts += int((np.sign(b4) != np.sign(b1)).sum())
    b4_ok = sign_drifts == 0 and max(diffs) <= .125
    # B1 was evaluated before outcome labels. It is the sole numerical fallback.
    chosen = 4 if b4_ok else 1
    data = panel_records(rows, truth, scored["scores"][str(chosen)])
    report = tables(data, rows["full_raw"])
    target = report["target_iso"]["overall"]
    selected_competence = (target["changed"][STRICT[2]]["correct"] == 1 and
                           target["stable"][STRICT[0]]["correct"] == 1)
    b4_metrics = tables(panel_records(rows, truth, scored["scores"]["4"]), rows["full_raw"])
    b4_target = b4_metrics["target_iso"]["overall"]
    b4_competence = b4_target["changed"][STRICT[2]]["correct"] == 1 and b4_target["stable"][STRICT[0]]["correct"] == 1
    passed = selected_competence and b4_competence
    return {"advance": passed, "batch": chosen, "decision": "generated_pass" if passed else "generated_competence_stop",
            "tables": report, "b4_competence": b4_competence,
            "numerical_parity": {"aligned_sign_or_tie_disagreements": sign_drifts,
                                 "maximum_abs_aligned_margin_difference": max(diffs), "passed": b4_ok,
                                 "b1_used_only_for_parity_failure": not b4_ok},
            "inherited_standalone_canary": starter}


def development_decision(data, batch):
    target = data["target_iso"]["overall"]["changed"]
    support, value = target[STRICT[0]]["correct"], target["pooled_value_point_accuracy"]
    passed = support >= 1 and value >= .5
    return {"advance": passed, "batch": batch, "decision": "development_pass" if passed else "development_stop",
            "target_iso_changed_strict_support_correct": support,
            "target_iso_changed_numeric_order_accuracy": value, "tables": data}


def compare(records, blind):
    lookup = grade.indexed(blind, "pair_id")
    pair_ids = sorted(lookup)
    blocks = [lookup[i]["block"] for i in pair_ids]
    check(len(pair_ids) == 27 and len(set(blocks)) == 8, "Unexpected fixed held-out units")
    generator = np.random.default_rng(grade.BOOTSTRAP_SEED)
    indices = grade.sample_points(blocks, generator)
    report = {}
    for label in grade.CLASSES:
        metrics = {}
        for metric in STRICT:
            values = np.array([[int(records[a][i][label][metric]) for i in pair_ids] for a in ARMS])
            cell = {}
            for name, weights in CONTRASTS.items():
                delta = np.asarray(weights) @ values
                cell[name] = {"delta": float(delta.mean()), "conditional_interval": grade.interval(delta[indices].mean(1))}
            metrics[metric] = cell
        report[label] = metrics
    return report


def grade_phase(trial, phase, path_truth, oracle_path):
    scored, score_digest, seal = load_scores(trial, phase)
    rows = trial.blind(phase)
    # This is the first opening of this phase's label file.
    truth = references.checked_json(path_truth, TRUTH[phase])
    check(len(truth) == UNITS[phase], "Frozen label count differs")
    batch = seal["batch_sizes"][0]
    if phase == "generated":
        decision = generated_decision(scored, rows, truth)
    else:
        all_records = panel_records(rows, truth, scored["scores"][str(batch)])
        report = tables(all_records, rows["full_raw"])
        if phase == "development":
            decision = development_decision(report, batch)
        else:
            oracle = references.load_oracle(oracle_path)
            baseline, checks, _ = references.evaluate_panel(rows["full_raw"], truth, oracle)
            check(checks == UNITS[phase] * 32, "Exact visible reference did not visit all held-out views")
            decision = {"complete": True, "batch": batch, "tables": report,
                        "contrasts": compare(all_records, rows["full_raw"]),
                        "conditional_draws": grade.BOOTSTRAP, "conditional_seed": grade.BOOTSTRAP_SEED,
                        "reference_same_retained_target_timeline_across_arms": baseline,
                        "reference_oracle_checks": checks,
                        "scope": "Repeated fixed cases and blocks, untouched model, descriptive rendering sensitivity"}
    decision.update({"phase": phase, "trial_sha256": trial.digest, "score_seal_sha256": score_digest,
                     "opened_truth_after_its_score_seal": True,
                     "preceding_decision_sha256": seal["preceding_decision_sha256"],
                     "timing": scored["timing"], "runtime": scored["runtime"],
                     "e143_original_b4_input_renderer_identity": batch == 4 if phase != "generated" else decision["batch"] == 4,
                     "e143_original_per_view_logit_bit_parity": "unmeasured; earlier private scores were not opened"})
    inherited.write(trial.path(phase, "decision"), decision)
    print("Sealed count-only decision for requested split.", flush=True)


def fixture(materializer_path, oracle_path):
    mod = inherited.external(materializer_path)
    oracle = mod.load_oracle(oracle_path)
    rows, truth, _ = mod.generated_panel(oracle)
    y = grade.indexed(truth[0]["views"], "id")

    class FakeReader:
        def __init__(self, arm, b4_delta=0.):
            self.by_text = {row["prompt"]: y[row["id"]]["expected"] for row in rows[arm][0]["views"]}
            self.b4_delta = b4_delta

        def read(self, prompts):
            fake = np.array([[2., -2., 0.] if self.by_text[prompt] == "A" else [-2., 2., 0.]
                             for prompt in prompts])
            if len(prompts) == 4:
                fake[:, 0] += self.b4_delta
            return fake, [10] * len(prompts)

    starter = {"values": 12, "choice_or_tie_changes": 0}
    b1, b4, drift, errors = {}, {}, {}, {}
    for arm in ARMS:
        b1[arm], _ = score_panel(FakeReader(arm), rows[arm], 1)
        b4[arm], _ = score_panel(FakeReader(arm), rows[arm], 4)
        drift[arm], _ = score_panel(FakeReader(arm, .25), rows[arm], 4)
        errors[arm], _ = score_panel(FakeReader(arm, 0.), rows[arm], 4)
        for row in errors[arm][0]["views"]:
            row["raw_ab"] = row["raw_ab"][::-1]
    good = generated_decision({"inherited_standalone_canary": starter, "scores": {"1": b1, "4": b4}}, rows, truth)
    fallback = generated_decision({"inherited_standalone_canary": starter, "scores": {"1": b1, "4": drift}}, rows, truth)
    failed = generated_decision({"inherited_standalone_canary": starter, "scores": {"1": b1, "4": errors}}, rows, truth)
    check(good["advance"] and good["batch"] == 4 and fallback["advance"] and fallback["batch"] == 1 and
          not failed["advance"] and fallback["numerical_parity"]["aligned_sign_or_tie_disagreements"] == 0,
          "Generated schedule selection did not respect predeclared parity")
    incompetent = generated_decision({"inherited_standalone_canary": starter, "scores": {"1": errors, "4": errors}}, rows, truth)
    check(not incompetent["advance"] and incompetent["batch"] == 4, "B1 rescued nonexistent competence")
    check(development_decision(good["tables"], 4)["advance"] and
          not development_decision(incompetent["tables"], 4)["advance"], "Development criterion changed")
    mock_holdout = [{"pair_id": str(i), "block": str(i % 8)} for i in range(27)]
    mock_results = {
        arm: {unit["pair_id"]: {
            source: {m: arm.endswith("_iso") for m in STRICT} for source in grade.CLASSES
        } for unit in mock_holdout} for arm in ARMS
    }
    contrasts = compare(mock_results, mock_holdout)
    for row in contrasts.values():
        for contrast in row.values():
            check(contrast["add_iso_full"] == {"delta": 1., "conditional_interval": [1., 1.]} and
                  contrast["interaction"] == {"delta": 0., "conditional_interval": [0., 0.]},
                  "Synthetic paired contrasts or within-block interval changed")
    # A failing aggregate must block held scoring before any truth or blind file is read.
    with TemporaryDirectory() as directory:
        work = Path(directory)
        trial = Trial(work, work / "not-opened-panel", "fixture-trial", {})
        generated_seal = trial.path("generated", "score-seal")
        inherited.write(generated_seal, {"source": "generated"})
        inherited.write(trial.path("generated", "decision"), {
            "phase": "generated", "trial_sha256": trial.digest, "advance": True, "batch": 4,
            "score_seal_sha256": inherited.digest(generated_seal),
        })
        grade_seal = trial.path("development", "score-seal")
        inherited.write(grade_seal, {"source": "generated"})
        inherited.write(trial.path("development", "decision"), {
            "phase": "development", "trial_sha256": trial.digest, "advance": False, "batch": 4,
            "score_seal_sha256": inherited.digest(grade_seal),
            "preceding_decision_sha256": inherited.digest(trial.path("generated", "decision")),
        })
        try:
            score_phase(trial, "test", work / "unused-helper", work / "unused-loader", work / "unused-model")
        except ValueError as error:
            check(str(error) == "Sealed gate has failed", "Holdout file read prior to failed gate")
        else:
            raise AssertionError("Scorer opened holdout with failed gate")
        try:
            grade_phase(trial, "test", work / "unused-truth", None)
        except ValueError as error:
            check(str(error) == "Sealed gate has failed", "Held truth read prior to failed gate")
        else:
            raise AssertionError("Grader accepted an absent held score seal")
    print("Generated scorer, mirrored exact grading, numerical fallback, and holdout custody checks passed.")


def cli():
    check(__debug__, "Shared E143 assertions must be enabled")
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="operation", required=True)
    for action in ("score", "grade", "ready"):
        sub = cmd.add_parser(action)
        for name in ("work", "panel"):
            sub.add_argument("--" + name, type=Path, required=True)
        sub.add_argument("--phase", choices=PHASES, required=True)
        if action == "score":
            for name in ("helper", "loader", "model"):
                sub.add_argument("--" + name, type=Path, required=True)
        if action == "grade":
            sub.add_argument("--truth", type=Path, required=True)
            sub.add_argument("--oracle", type=Path, required=True)
    sub = cmd.add_parser("fixture")
    sub.add_argument("--materializer", type=Path, required=True)
    sub.add_argument("--oracle", type=Path, required=True)
    a = parser.parse_args()
    if a.operation == "fixture":
        fixture(a.materializer, a.oracle)
    else:
        trial = Trial.open(a.work, a.panel)
        if a.operation == "score":
            score_phase(trial, a.phase, a.helper, a.loader, a.model)
        elif a.operation == "grade":
            grade_phase(trial, a.phase, a.truth, a.oracle)
        else:
            check(a.phase != "generated", "Generated is the initial score phase")
            try:
                trial.signature(a.phase)
            except ValueError as error:
                if str(error) == "Sealed gate has failed":
                    return 4
                raise
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
