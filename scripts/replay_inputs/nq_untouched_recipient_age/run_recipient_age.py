"""Qualify and evaluate cross-age donor edits in one untouched Llama recipient."""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from unittest.mock import patch

import age_dose_planner as planner
import common_recipient_case as experiment
import run_cross_geometry as geometry
import run_matched_dose_development as previous
from run_base_span_case import untouched_stack


STUDY = "kam-nq-untouched-recipient-age-factorial-v1"
PROTOCOL = "382b212f280412b9c072a3c6aa18763ea8845793e30af559b9fde45ab3d5523c"
BANDS = ("2k-4k", "4k-8k")
CROSS_STAGE = "2b324d895212b6c226a6836b2b17ee31b21be2e36290dbc3a6842c309644d105"
CROSS_FITS = {
    731201: ("54218668", "7ee63a250247c13c34c9b424bbc5b98d9cac04df7f99ebaca933c2b8c69ae9f2"),
    731211: ("54218669", "934d1219547f8de0c5e129aa4b3458b36a769bf17ef3ae94e835871ad4ea769c"),
    731221: ("54218583", "ebbb177c9d4a2b1591c90f9a375205bfc6a22a16a6f1cf1834168d3ab7683863"),
}
native, base, require = previous.native, previous.baseline, previous.require
ENV = "KAM_NQ_RECIPIENT_"


def setting(name):
    return os.environ[f"{ENV}{name}"]


def admitted_stage():
    stage, output = (Path(setting(name)) for name in ("STAGE", "OUTPUT"))
    pin = setting("STAGE_SHA256")
    native.owner_dir(stage)
    native.owner_dir(output)
    native.signed(stage / "SOURCE.sha256", pin, bytes_out=False)
    native.signed(stage / "PROTOCOL.md", PROTOCOL, bytes_out=False)
    return output, pin


def cases_for(args, context, material):
    cases = previous.fresh.read_cases(args.engineering_dir, context.source, material)
    require(len(cases) == 16, "the complete original engineering role is required")
    return cases


def band(width):
    require(type(width) is int and 2048 <= width <= 8128, "original prompt width outside the two bands")
    return BANDS[int(width > 4096)]


@contextmanager
def frozen_recipient(args, context):
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_pretrained_adapters import mixed_precision
    from run_fit_probe import verify_registered_model
    from run_native_forward import approved_imports, native_precision, read_reference_fits

    approved_imports(args.stage)
    require(native_precision() == native.REFERENCE_PRECISION, "the exact archived native runtime is required")
    identities = [fit["identity"] for seed in previous.SEEDS
                  for fit in read_reference_fits(args.work, context.authority, seed).fits.values()]
    require(verify_registered_model(args.root, identities)
            == (native.MODEL, native.REVISION, native.REFERENCE_PRECISION["gpu"]),
            "the untouched base model is different from the original paired fits")
    native.signed(args.root / "model" / "tokenizer_config.json", native.TOKENIZER_CONFIG_SHA256, bytes_out=False)
    model, _ = load_registered_model(args.root)
    require(tuple(layers_for(model)) == native.LAYERS and not model.training,
            "the untouched base layer layout or mode differs")
    with untouched_stack(model) as stack:
        yield model, stack, mixed_precision
    require(native_precision() == native.REFERENCE_PRECISION, "native precision changed during the recipient replay")


def authority(args, context, material, pin, seed):
    cross = Path(setting("CROSS_RESULTS"))
    native.owner_dir(cross)
    job, digest = CROSS_FITS[seed]
    comparison = native.read_json(cross / f"cross-geometry-seed-{seed}.safe.json", digest, private=True)
    checkpoint_pins = {f"{arm}:{age}": base.previous.checkpoint(context, (seed, arm, age))
                       for arm in previous.ARMS for age in previous.AGES}
    require(comparison["seed"] == seed and comparison["job_id"] == job and comparison["stage_sha256"] == CROSS_STAGE
            and comparison["engineering_materialization_sha256"] == base.ENGINEERING
            and comparison["wire_sha256"] == material["wire_sha256"] and comparison["checkpoints"] == checkpoint_pins
            and comparison["physical_gate_replayed_exact"] is True
            and comparison["held_role_opened"] is comparison["logits_scored"] is False,
            "the native cross-checkpoint design is not bound to these original recipients and fits")
    return {
        "study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": pin,
        "wire_sha256": material["wire_sha256"], "engineering_materialization_sha256": base.ENGINEERING,
        "parent_geometry_sha256": digest, "seed": seed, "checkpoints": checkpoint_pins,
        "held_role_opened": False, "raw_activations_exported": False,
    }


def paired_donors(args, context, material, cases):
    inputs = [geometry.frozen.project_engineering_case(case, material, ordinal=i) for i, case in enumerate(cases)]
    writes = [{arm: {} for arm in previous.ARMS} for _ in cases]
    for arm in previous.ARMS:
        for age in previous.AGES:
            with base.previous.native_model(args, context, (args.seed, arm, age)) as runtime:
                for item, case in zip(writes, inputs, strict=True):
                    endpoints, pre = geometry.capture_with_preadd(runtime, case)
                    require(endpoints.checks["edited_forwards"] == endpoints.checks["answer_head_calls"] == 0
                            and endpoints.checks["downstream_blocks_executed"] == 0
                            and endpoints.checks["same_host_diagonals_bitwise"] is True,
                            "the fitted donor observation must be outcome blind")
                    item[arm][age] = {group: {host: pre[group][host]["u"] for host in experiment.HOSTS}
                                      for group in experiment.GROUPS}
            del runtime
    return writes


def word_commitment(value):
    if isinstance(value, dict):
        return {str(key): word_commitment(child) for key, child in value.items()}
    require(value.device.type == "cpu" and value.dtype.is_floating_point, "expected inner represented numeric words")
    return sha256(value.contiguous().view(experiment.torch.uint8).numpy().tobytes()).hexdigest()


def summarize_plan(case, stocks, source, plan):
    return {
        "id": case.row["id"], "width": case.row["prompt_width"],
        "eligible": bool(plan.passed and plan.base_high_passed),
        "treatment_passed": bool(plan.passed), "high_control_passed": bool(plan.base_high_passed),
        "reason_codes": list(plan.reason_codes), "targets": plan.targets, "geometry": plan.geometry,
        "stock_words_sha256": word_commitment(stocks), "donor_words_sha256": word_commitment(source),
        "treatment_words_sha256": word_commitment(plan.issued), "full_control_words_sha256": word_commitment(plan.base_full),
        "high_control_words_sha256": word_commitment(plan.base_high),
    }


def report_locally(folder, seed, case_rows, meta, job):
    native.owner_dir(folder)
    prefix = folder / f"physical-{seed}"
    require(not os.path.lexists(prefix), "seed physical report already exists")
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=folder, prefix=".recipient-physical-") as scope:
        pending = Path(scope) / "results"
        pending.mkdir(mode=0o700)
        tape = pending / "geometry.private.json"
        native.write_once(tape, {**meta, "phase": "physical", "job_id": job, "rows": case_rows})
        counts = Counter(band(row["width"]) for row in case_rows if row["eligible"])
        stops = Counter(reason for row in case_rows for reason in row["reason_codes"])
        native.write_once(pending / "execution.safe.json", {
            **meta, "phase": "physical", "job_id": job, "tape_sha256": previous.digest(tape),
            "eligible_by_width": {key: counts[key] for key in BANDS}, "reason_counts": dict(stops),
            "articles": len(case_rows), "answer_head_calls": 0, "edited_model_forwards": 0,
            "individual_geometry_exported": False,
        })
        os.rename(pending, prefix)
    return prefix / "execution.safe.json"


def load_previous_phase(root, args, context, material, pin, phase, *, physical_sha=None):
    require(args.state is not None and len(args.state) == 3, "three exact native fit receipts are required")
    verified = {}
    for seed_text, job, exec_sha, tape_sha in args.state:
        require(seed_text in tuple(map(str, previous.SEEDS)), "unexpected native seed")
        seed = int(seed_text)
        require(seed not in verified and previous.old.job_id(job) and job != args.job_id
                and all(map(previous.old.pin, (exec_sha, tape_sha))), "unexpected receipt identity")
        folder = root / f"{phase}-{seed}"
        native.owner_dir(folder)
        recorded = native.read_json(folder / "execution.safe.json", exec_sha, private=True)
        meta = {**authority(args, context, material, pin, seed), "phase": phase, "job_id": job}
        if physical_sha is not None:
            meta["physical_grade_sha256"] = physical_sha
        require({key: recorded[key] for key in meta} == meta and recorded["tape_sha256"] == tape_sha,
                "the physical or behavioral receipt differs from its native commitment")
        name = "geometry.private.json" if phase == "physical" else "scores.private.json"
        tape = native.read_json(folder / name, tape_sha, private=True)
        require({key: tape[key] for key in meta} == meta, "the native per-case tape header differs")
        verified[seed] = {"job_id": job, "execution_sha256": exec_sha, "tape_sha256": tape_sha, "rows": tape["rows"]}
    require(len({item["job_id"] for item in verified.values()}) == 3, "duplicate native GPU job")
    return verified


def seal_geometry(args, context, material, root, pin, cases):
    fits = load_previous_phase(root, args, context, material, pin, "physical")
    roster = [(case.row["id"], case.row["prompt_width"]) for case in cases]
    for state in fits.values():
        require([(row["id"], row["width"]) for row in state["rows"]] == roster,
                "a geometry report lost the original untouched engineering roster")
    eligible = []
    for index, (item, width) in enumerate(roster):
        if all(state["rows"][index]["eligible"] is True for state in fits.values()):
            eligible.append({"id": item, "width": width})
    counts = Counter(band(item["width"]) for item in eligible)
    ids = {str(seed): {key: value for key, value in item.items() if key != "rows"} for seed, item in fits.items()}
    meta = {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": pin, "job_id": args.job_id, "seed_jobs": ids,
            "held_role_opened": False, "scores_opened": False, "articles_considered": len(roster),
            "admitted_articles": len(eligible), "admitted_by_width": {key: counts[key] for key in BANDS},
            "physical_advance": len(eligible) >= 12 and min(counts[key] for key in BANDS) >= 6}
    locked = root / f"physical-roster-{args.job_id}.private.json"
    native.write_once(locked, {**meta, "eligible": eligible})
    released = root / f"physical-grade-{args.job_id}.safe.json"
    native.write_once(released, {**meta, "roster_sha256": previous.digest(locked)})
    return released


def read_seal(root, pin):
    job, safe_sha = (setting(key) for key in ("PHYSICAL_JOB", "PHYSICAL_SHA256"))
    require(previous.old.job_id(job) and previous.old.pin(safe_sha), "missing independent physical seal admission")
    safe = native.read_json(root / f"physical-grade-{job}.safe.json", safe_sha, private=True)
    require(safe["stage_sha256"] == pin and safe["job_id"] == job and safe["physical_advance"] is True
            and safe["scores_opened"] is safe["held_role_opened"] is False, "the exact prior physical gate must pass")
    private = native.read_json(root / f"physical-roster-{job}.private.json", safe["roster_sha256"], private=True)
    require({k: v for k, v in private.items() if k != "eligible"} == {k: v for k, v in safe.items() if k != "roster_sha256"},
            "the selected engineering role changed across the physical admission")
    return safe_sha, safe, private["eligible"]


def run_seed(args, context, material, _physical):
    root, pin = admitted_stage()
    require(args.seed in previous.SEEDS and args.state is None and args.dose_stage_sha256 == geometry.BEHAVIOR_STAGE,
            "the source requires one original paired fit and exact ancestor")
    mode = setting("PHASE")
    require(mode in ("physical", "score"), "unknown native phase")
    require(not os.path.lexists(root / f"{mode}-{args.seed}"), "this native fit phase already exists")
    cases = cases_for(args, context, material)
    meta = authority(args, context, material, pin, args.seed)
    if mode == "score":
        safe_sha, sealed, roster = read_seal(root, pin)
        seed_record = sealed["seed_jobs"][str(args.seed)]
        expected = native.read_json(root / f"physical-{args.seed}" / "geometry.private.json",
                                    seed_record["tape_sha256"], private=True)
        require(expected["job_id"] == seed_record["job_id"] and expected["seed"] == args.seed,
                "replay seed differs from the physical gate")
    donors = paired_donors(args, context, material, cases)
    with frozen_recipient(args, context) as recipient:
        stocks = [experiment.base_banks(*recipient, case, i) for i, case in enumerate(cases)]
        plans = [planner.plan_age_transport(a, b) for a, b in zip(stocks, donors, strict=True)]
        rows = [summarize_plan(case, stock, donor, plan)
                for case, stock, donor, plan in zip(cases, stocks, donors, plans, strict=True)]
        if mode == "physical":
            return report_locally(root, args.seed, rows, meta, args.job_id)
        require(native.canon(rows) == native.canon(expected["rows"]),
                "the recomputed physical source words, doses or admission differ before any scoring")
        should_score = {row["id"] for row in roster}
        chosen = [(i, case, stocks[i], plans[i]) for i, case in enumerate(cases) if case.row["id"] in should_score]
        require([{"id": case.row["id"], "width": case.row["prompt_width"]} for _, case, _, _ in chosen] == roster,
                "wrong common engineering subset")
        extrema = set(previous.fresh.development.extremes([case for _, case, _, _ in chosen]))
        values = [experiment.score_case(*recipient, case, ordinal, stock, plan, canary=index in extrema)
                  for index, (ordinal, case, stock, plan) in enumerate(chosen)]
    common = {**meta, "phase": "score", "job_id": args.job_id, "physical_grade_sha256": safe_sha}
    folder = root / f"score-{args.seed}"
    folder.mkdir(mode=0o700)
    tape = folder / "scores.private.json"
    native.write_once(tape, {**common, "rows": values})
    output = folder / "execution.safe.json"
    native.write_once(output, {**common, "tape_sha256": previous.digest(tape), "scoring_articles": len(values),
                               "individual_scores_exported": False, "technical_canaries": len(extrema)})
    return output


def reduce_cpu(args, context, material, _physical):
    root, pin = admitted_stage()
    require(args.seed is None and args.dose_stage_sha256 == geometry.BEHAVIOR_STAGE,
            "CPU phase requires a new grade and no native fit request")
    if setting("PHASE") == "seal":
        return seal_geometry(args, context, material, root, pin, cases_for(args, context, material))
    require(setting("PHASE") == "grade", "unknown CPU phase")
    safe_sha, _, roster = read_seal(root, pin)
    from recipient_age_statistics import summarize
    fits = load_previous_phase(root, args, context, material, pin, "score", physical_sha=safe_sha)
    compare = {seed: item["rows"] for seed, item in fits.items()}
    result = summarize(compare, roster)
    meta = {str(seed): {key: value for key, value in item.items() if key != "rows"} for seed, item in fits.items()}
    output = root / f"recipient-age-{args.job_id}.safe.json"
    native.write_once(output, {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": pin,
                               "job_id": args.job_id, "physical_grade_sha256": safe_sha, "seed_jobs": meta,
                               "analysis": result, "held_role_opened": False, "individual_scores_exported": False})
    return output


def main():
    with patch.object(previous, "score_seed", run_seed), patch.object(previous, "grade", reduce_cpu):
        previous.main()


if __name__ == "__main__":
    main()
