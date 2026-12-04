"""Exercise author parity, pinned owner custody and pair bootstrap on invented rows."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import grade_standard_contrast as grader


def seal(path, value, *, replace=False):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    with path.open("wb" if replace else "xb") as out:
        out.write(payload)
    path.chmod(0o600)
    return sha256(payload).hexdigest()


def invented_gold():
    rows = []
    for count, start, components, historical in ((820, 0, 76, True), (154, 76, 21, False)):
        for i in range(count):
            ordinal = len(rows)
            rows.append({"ordinal": ordinal, "id": f"INVENTED-PAIR-{ordinal}", "component": start + i % components,
                         "history_reserved": historical, "edit_pattern": grader.EDIT_PATTERNS[ordinal % 8],
                         "original_answers": [f"red apple {ordinal}", f"red fruit {ordinal}"],
                         "edited_answers": [f"blue apple {ordinal}", f"blue fruit {ordinal}"]})
    return {"study": grader.STUDY, "protocol_sha256": grader.PROTOCOL_PIN, "rows": rows}


def invented_models(args, config, models, adapters, source, gold, *, amended=False, fault=None):
    clocks = {"b8": [.1, .12], "b4": [.07, .08]}
    amendment = {"batch_amendment_sha256": grader.BATCH_AMENDMENT_PIN} if amended else {}
    parity = grader.AMENDED_PARITY_FIELDS if amended else grader.PARITY_FIELDS
    physical = grader.AMENDED_PHYSICAL_GEOMETRY if amended else {}
    if amended:
        clocks.pop("b4")
    overwrite = args.manifest.exists()
    artifacts = {}
    for index, key in enumerate(models):
        folder = args.work / key
        folder.mkdir(mode=0o700, exist_ok=overwrite)
        last = index == len(models) - 1
        job = str(54050000 + index)
        binding = grader.BINDING | {"source_receipt_sha256": args.source_pin, "model_key": key} | amendment
        timing = binding | physical | dict.fromkeys(parity, True) | {
            "actual_cache_parity": {"cases": 2, "same_argmax": 2, "mean_abs": .003, "max_abs": .01},
            "native_wire_opened_before_admission": False, "native_geometry": source["geometry"],
            "forced_physical_width": source["geometry"]["max_native_prompt_tokens"],
            "warmed_forced_64_batch_s": clocks, "load_wall_s": 10., "projection_s": 120.,
            "memory": {"peak_allocated_bytes": 62, "peak_reserved_bytes": 80},
            "go": True, "effective_eos_ids": [128001, 128009],
        }
        if fault == "tail_admission" and last:
            timing["generated_tail_b8_duplicate_parity"] = False
        if fault == "old_timing" and last:
            timing.pop("batch_amendment_sha256")
        if fault == "physical_shape" and last:
            timing["physical_batches"] -= 1
        if fault == "forecast_without_repeats" and last:
            runtime = config["runtime"]
            timing["projection_s"] = (timing["load_wall_s"] + runtime["projection_slack"] *
                                      244 * max(clocks["b8"]) + runtime["closeout_seconds"])
        timing_pin = seal(folder / "timing-admission.json", timing, replace=overwrite)
        predictions = []
        for row in gold["rows"]:
            ordinal = row["ordinal"]
            for side, key_name in enumerate(("original_answers", "edited_answers")):
                completion = row[key_name][ordinal % 2].upper() + "!"
                if key.endswith("-dot") and ordinal % 3 == 0:
                    completion = "generic wrong"
                stop = "eos"
                n = 3
                if key.startswith("0-") and ordinal == 0:
                    completion = "..." if side == 0 else "generic wrong"
                    if side:
                        stop, n = "budget", 64
                predictions.append({"ordinal": 2 * ordinal + side, "completion": completion,
                                    "stop": stop, "generated_tokens": n})
        result = binding | {
            "blind_wire_sha256": source["blind_wire_sha256"], "adapter_sha256": adapters[key],
            "timing_admission_sha256": timing_pin, "gpu": config["runtime"]["gpu"],
            "eos_ids": timing["effective_eos_ids"], "native_batch_seconds": [.1] * 244,
            "first_native_batch_repeated_exactly": True,
            "tail_native_batch_repeated_exactly": not (fault == "repeat" and last),
            "application_s": 100., "memory": timing["memory"], "rows": predictions,
        }
        if amended:
            result["tail_native_duplicates_exact"] = not (fault == "native_duplicates" and last)
        if fault == "old_prediction" and last:
            result.pop("batch_amendment_sha256")
        if fault == "duplicate_scored_ordinals" and last:
            result["rows"] = [*predictions, *predictions[-4:]]
        output_pin = seal(folder / "predictions.json", result, replace=overwrite)
        terminal = binding | {"status": "complete", "rows": 1948, "gold_accessed": False,
                              "output_sha256": output_pin, "timing_admission_sha256": timing_pin}
        if fault == "old_terminal" and last:
            terminal.pop("batch_amendment_sha256")
        terminal_pin = seal(folder / "terminal.json", terminal, replace=overwrite)
        artifacts[key] = {"job_id": job, "terminal_sha256": terminal_pin, "predictions_sha256": output_pin,
                          "timing_admission_sha256": timing_pin}
    args.job = [f"{key}={entry['job_id']}" for key, entry in artifacts.items()]
    args.manifest_pin = seal(args.manifest, {
        "study": grader.STUDY, "protocol_sha256": grader.PROTOCOL_PIN,
        "source_receipt_sha256": args.source_pin, "models": artifacts,
    } | amendment, replace=overwrite)


def reject(callback, text):
    try:
        callback()
    except ValueError as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError("unexpected grading release from invalid artifacts")


def small_bootstrap():
    rows = np.asarray([0, 0, 0, 1, 2, 2, 3])
    seed = 77
    draws = 83
    differences = np.arange(3 * len(rows) * len(grader.EFFECT_METRICS), dtype=np.float64).reshape(3, len(rows), -1) / 123
    actual = grader.crossed_bootstrap(differences, rows, draws=draws, random_seed=seed)
    rng = np.random.Generator(np.random.PCG64(seed))
    fits = rng.integers(3, size=(draws, 3))
    source = rng.integers(4, size=(draws, 4))
    crossed, conditional = [], []
    for fit_ids, component_ids in zip(fits, source, strict=True):
        held = np.concatenate([np.flatnonzero(rows == index) for index in component_ids])
        crossed.append(differences[fit_ids][:, held].mean(axis=(0, 1)) * 100)
        conditional.append(differences[:, held].mean(axis=(0, 1)) * 100)
    for idx, name in enumerate(grader.EFFECT_METRICS):
        np.testing.assert_allclose(actual[name]["crossed_paired_seed_and_component_95_pp"],
                                   np.quantile(crossed, (0.025, 0.975), axis=0)[:, idx], rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual[name]["fixed_fit_component_only_95_pp"],
                                   np.quantile(conditional, (0.025, 0.975), axis=0)[:, idx], rtol=0, atol=1e-12)


def exercise(e314_stage, author):
    with TemporaryDirectory(prefix="kam-ropes-generated-owner-fixture-") as temp:
        root = Path(temp)
        args = SimpleNamespace(e314_stage=e314_stage, author=author, work=root / "work", manifest=root / "manifest.json",
                               source=root / "source.json", gold=root / "gold.json", out=root / "output.json",
                               batch_amendment=None)
        args.work.mkdir(mode=0o700)
        cfg, models, adapters, _ = grader.load_e314(e314_stage)
        gold = invented_gold()
        source = grader.BINDING | {
            "source_census_sha256": grader.SOURCE_CENSUS_PIN, "pairs": 974, "paired_components": 97,
            "author_members_sha256": grader.AUTHOR_MEMBERS, "blind_wire_sha256": "1" * 64,
            "gold_sha256": seal(args.gold, gold),
            "geometry": {"rows": 1948, "batches": 244, "full_batches": 243, "tail_batch_size": 4,
                         "min_native_prompt_tokens": 11, "max_native_prompt_tokens": 45,
                         "physical_batch_width_histogram": [[4, 45, 1], [8, 18, 200], [8, 44, 43]]},
        }
        args.source_pin = seal(args.source, source)
        invented_models(args, cfg, models, adapters, source, gold)
        reject(lambda: grader.grade(args), "outside the independently reproduced freeze")
        result = grader.grade(args, expected_source_pin=args.source_pin)
        assert result["all_seven_native_readers_authenticated_before_gold"]
        assert result["all_author_pairs"] == 974 and result["outside_history_pairs"] == 154
        metrics = result["results"]
        assert metrics["decisions"]["robustness_claim_authorized"]
        contrast = metrics["paired_full_population"]
        assert np.isclose(contrast["edited_em"]["kam_minus_dot_pp"], 100 * 325 / 974)
        assert contrast["edited_minus_original_em_gain"]["kam_minus_dot_pp"] == 0
        assert metrics["outside_history_descriptive"]["components"] == 21
        assert len(metrics["outside_history_descriptive"]["matched_differences"]["edited_em"]
                   ["leave_one_component_out_min_max_pp"]) == 2
        baseline = metrics["models"]["0-untouched-pretrained"]["all_author_pairs"]
        assert baseline["normalized_blank_counts"] == {"original": 1, "edited": 0}
        assert baseline["cap_hit_counts"] == {"original": 0, "edited": 1}
        assert "INVENTED-PAIR-" not in json.dumps(result) and "red apple" not in json.dumps(result)
        assert sum(metrics["all_edit_type_pair_counts"].values()) == 974
        broken = deepcopy(gold)
        broken["rows"][0]["history_reserved"] = False
        reject(lambda: grader.gold_rows(broken), "split a complete source component")

        opened = []
        read = grader.read_bytes

        def watch(path, **kwargs):
            if path == args.gold or path == args.author:
                opened.append(path)
            return read(path, **kwargs)

        latest = args.work / models[-1] / "predictions.json"
        saved = latest.read_bytes()
        latest.write_bytes(saved + b"\n")
        with patch.object(grader, "read_bytes", watch):
            reject(lambda: grader.grade(args, expected_source_pin=args.source_pin), "SHA-256 authentication")
        assert not opened
        invented_models(args, cfg, models, adapters, source, gold, fault="repeat")
        with patch.object(grader, "read_bytes", watch):
            reject(lambda: grader.grade(args, expected_source_pin=args.source_pin), "native repeats")
        assert not opened

        # An old manifest, or one old terminal in an otherwise freshly sealed
        # repair, must be rejected before author code or gold is opened.
        amendment = Path(grader.__file__).with_name("BATCH_AMENDMENT.md")
        args.batch_amendment = root / "changed_amendment.md"
        args.batch_amendment.write_bytes(amendment.read_bytes() + b"\n")
        with patch.object(grader, "read_bytes", watch):
            reject(lambda: grader.grade(args, expected_source_pin=args.source_pin), "SHA-256 authentication")
        args.batch_amendment = amendment
        with patch.object(grader, "read_bytes", watch):
            reject(lambda: grader.grade(args, expected_source_pin=args.source_pin), "manifest scope")
        for fault, message in (
            ("old_terminal", "terminal receipt"),
            ("old_timing", "timing admission"),
            ("old_prediction", "native repeats"),
            ("tail_admission", "timing admission"),
            ("physical_shape", "timing admission"),
            ("forecast_without_repeats", "omitted a native batch"),
            ("native_duplicates", "native repeats"),
            ("duplicate_scored_ordinals", "full interleaved native denominator"),
        ):
            invented_models(args, cfg, models, adapters, source, gold, amended=True, fault=fault)
            with patch.object(grader, "read_bytes", watch):
                reject(lambda: grader.grade(args, expected_source_pin=args.source_pin), message)
        assert not opened
        invented_models(args, cfg, models, adapters, source, gold, amended=True)
        repaired = grader.grade(args, expected_source_pin=args.source_pin)
        assert repaired["results"] == result["results"]
        assert repaired["native_geometry"] == result["native_geometry"] == source["geometry"]
        assert repaired["batch_amendment_sha256"] == grader.BATCH_AMENDMENT_PIN
        assert repaired["physical_batch_geometry"] == {"physical_batch_size": 8, "physical_batches": 244,
            "scored_rows": 1948, "scored_tail_rows": 4, "tail_native_duplicates_exact_in_all_seven_fits": True}
        args.batch_amendment = None
        with patch.object(grader, "read_bytes", watch):
            reject(lambda: grader.grade(args, expected_source_pin=args.source_pin), "manifest scope")
        assert not opened


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--e314-stage", required=True, type=Path)
    parser.add_argument("--author", required=True, type=Path)
    args = parser.parse_args()
    small_bootstrap()
    exercise(args.e314_stage, args.author)
    print("Generated ROPES v1/v2 owner grading, exact author scoring, version fences and paired bootstrap passed.")


if __name__ == "__main__":
    main()
