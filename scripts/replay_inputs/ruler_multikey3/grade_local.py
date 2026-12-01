"""Grade only a complete sealed RULER run against separately controlled local truth."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "e154-stage"))
from common import HERE, check, checked, digest, keyed, read, spec, write

from materialize import UUIDV4, normalized_score_api, score_predictions

import re


def verify_author_scoring(upstream):
    lock = read(HERE.parent / "execution-lock.json")
    for rel in ("scripts/eval/evaluate.py", "scripts/eval/synthetic/constants.py"):
        checked(upstream / rel, lock["upstream_sha256"][rel])
    checked(HERE.parent / "materialize.py", lock["local_sha256"]["materialize.py"])


def validate_generation(run, expected_seal, execution, panel_protocol, admission):
    terminal = read(run / "terminal.json")
    check(terminal["status"] == "sealed-complete" and terminal["held_truth_opened"] is False and
          terminal["score_seal_sha256"] == expected_seal, "No complete externally committed score seal")
    seal = json.loads(checked(run / "score-seal.json", expected_seal))
    check(seal["phase"] == "test" and seal["held_truth_opened"] is False and
          seal["stage_lock_sha256"] == digest(HERE / "stage-lock.json") and
          seal["execution_sha256"] == digest(HERE / "execution.json") and
          seal["panel_admission_sha256"] == execution["panel_admission_sha256"] and
          seal["runtime"] == execution["runtime"], "Unexpected score seal provenance")
    check(seal["held_blind_sha256"] == {str(w): admission["artifacts"][f"blind/test-{w}.jsonl"]["sha256"]
                                       for w in execution["widths"]}, "Held score seal bound to different prompts")
    timing = json.loads(checked(run / "timing-admission.json", seal["timing_admission_sha256"]))
    check(timing["go"] and timing["held_prompts_opened"] is False and timing["held_truth_opened"] is False and
          timing["effective_eos_token_ids"] == seal["effective_eos_token_ids"] and
          timing["projected_all_in_s"] <= execution["timing"]["projection_cap_seconds"] and
          timing["max_measured_device_bytes"] <= execution["timing"]["reserved_cap_bytes"], "Preflight gate not admitted")
    names = {keyed(triple) for triple in execution["checkpoint_order"]}
    check(set(seal["raw_continuation_sha256"]) == names and seal["complete_assignments"] == len(names),
          "Partial checkpoint output cannot be graded")
    raw = {}
    for name in names:
        result = json.loads(checked(run / f"private-{name}.json", seal["raw_continuation_sha256"][name]))
        check(result["tag"] == name and set(result["by_width"]) == {"4096", "8192"},
              "Private score assignment or width changed")
        for w, value in result["by_width"].items():
            rows = value["rows"]
            n = panel_protocol["panels"][f"test-{w}"]["num_samples"]
            check(len(rows) == n and len({r["id"] for r in rows}) == n, "Missing or duplicate completion")
            check(all(isinstance(r["completion"], str) and
                      len(r["id"]) == 64 and r["prompt_tokens"] + execution["generation_cap"] <= int(w) and
                      (r["stop"] == "eos" and r["decode_steps"] == r["generated_tokens"] + 1
                       <= execution["generation_cap"] or r["stop"] == "budget" and
                       r["decode_steps"] == r["generated_tokens"] == execution["generation_cap"])
                      for r in rows), "Malformed generation event or budget")
        raw[name] = result
    return raw, seal, timing


def gather_truth(truth, w, admission, n):
    check(truth.resolve().name == "truth", "Expected exact separate truth folder")
    name = f"test-{w}.jsonl"
    expected = admission["artifacts"]["truth/" + name]
    raw = checked(truth / name, expected["sha256"])
    parsed = [json.loads(x) for x in raw.splitlines()]
    check(len(raw) == expected["bytes"] and len(parsed) == n and len({r["id"] for r in parsed}) == n and
          all(set(r) == {"id", "outputs", "target_token_position", "canonical_record_index", "number_of_records"} and
              len(r["outputs"]) == 1 and re.fullmatch(UUIDV4, r["outputs"][0]) for r in parsed),
          "Sealed gold file no longer matches exact UUID benchmark")
    return parsed


def clean_bits(predictions, references, postprocess):
    clean = [postprocess(p, {}) for p in predictions]
    expected = [r[0] for r in references]
    return {
        "official": np.asarray([g.lower() in p.lower() for g, p in zip(expected, clean, strict=True)], dtype=float),
        "strict": np.asarray([g == p for g, p in zip(expected, clean, strict=True)], dtype=float),
    }


def effects(per_checkpoint, seeds, rng, draws):
    references = per_checkpoint["0-untouched-pretrained"]
    count = len(references["official"])
    row_indices = rng.integers(0, count, (draws, count))
    seed_indices = rng.integers(0, len(seeds), (draws, len(seeds)))
    result = {}
    for key in ("official", "strict"):
        base = references[key]
        kam = np.stack([per_checkpoint[f"{s}-lower_lr_kl05-kam"][key] for s in seeds])
        dot = np.stack([per_checkpoint[f"{s}-lower_lr_kl05-dot"][key] for s in seeds])
        items = {"kam_minus_dot": kam - dot, "kam_minus_untouched": kam - base, "dot_minus_untouched": dot - base}
        result[key] = {}
        for name, delta in items.items():
            crossed = delta[seed_indices[:, :, None], row_indices[:, None, :]].mean((1, 2))
            result[key][name] = {"percentage_points": 100. * float(delta.mean()),
                                 "paired_95_interval_percentage_points": [100. * float(x) for x in np.quantile(crossed, (.025, .975))],
                                 "seed_deltas_percentage_points": {str(s): 100. * float(row.mean())
                                                                    for s, row in zip(seeds, delta, strict=True)}}
    return result


def grade(args):
    execution, panel_protocol, admission = spec()
    verify_author_scoring(args.upstream)
    raw, seal, timing = validate_generation(args.run, args.expected_score_seal, execution, panel_protocol, admission)
    postprocess, _ = normalized_score_api(args.upstream)
    results = {}
    rng = np.random.default_rng(execution["score"]["bootstrap_seed"])
    for w in execution["widths"]:
        selected = str(w)
        size = panel_protocol["panels"][f"test-{w}"]["num_samples"]
        # First scored gold access occurs only after checking every model/config commitment.
        locked_truth = gather_truth(args.truth, w, admission, size)
        expected = [r["outputs"] for r in locked_truth]
        ids = [r["id"] for r in locked_truth]
        outcomes, tables = {}, {}
        for arm, source in raw.items():
            result = source["by_width"][selected]
            rows = result["rows"]
            check([v["id"] for v in rows] == ids, "Score-to-truth exact order and identity changed")
            pred = [v["completion"] for v in rows]
            table = score_predictions(pred, expected, args.upstream)
            outcomes[arm] = clean_bits(pred, expected, postprocess)
            check(int(outcomes[arm]["official"].sum()) == table["official_hits"] and
                  int(outcomes[arm]["strict"].sum()) == table["strict_hits"], "Metric implementation diverged")
            widths = [r["prompt_tokens"] for r in rows]
            table.update({"scored_prompt_tokens": [min(widths), statistics.median(widths), max(widths)],
                          "decoded_budget_exhausted": sum(r["stop"] == "budget" for r in rows),
                          "runtime": result["summary"], "device_peak": source["peak"]})
            tables[arm] = table
        results[selected] = {
            "checkpoint_metrics": tables,
            "paired_checkpoint_effects": effects(outcomes, panel_protocol["paired_fit_seeds"], rng,
                                                execution["score"]["bootstrap_draws"]),
        }
    rollup = {"study": execution["study"], "score_seal_sha256": args.expected_score_seal,
              "panel_admission_sha256": execution["panel_admission_sha256"],
              "effective_eos_token_ids": seal["effective_eos_token_ids"],
              "separate_widths_no_pairing_across_lengths": True,
              "runtime": seal["runtime"], "timing_admission": timing,
              "bootstrap_draws": execution["score"]["bootstrap_draws"],
              "bootstrap_seed": execution["score"]["bootstrap_seed"],
              "by_width": results, "opened_gold_only_after_all_outcomes_sealed": True}
    write(args.out, rollup)
    print("Graded official RULER and strict exact-match separately for both sealed widths.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("run", "truth", "upstream", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--expected-score-seal", required=True)
    grade(parser.parse_args())
