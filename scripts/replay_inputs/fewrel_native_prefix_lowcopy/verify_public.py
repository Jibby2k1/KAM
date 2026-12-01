#!/usr/bin/env python3
"""Audit the generated fixture, dependency lock and anonymous timing aggregate."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


BASE = Path(__file__).resolve().parent
PREVIOUS = BASE.parent / "fewrel_native_prefix_warm_panel"
ANCESTOR = BASE.parent / "fewrel_native_prefix"
RESULT = BASE.parents[2] / "results/general_benchmarks_evidence_loss/ld-fewrel-native-prefix-lowcopy.json.gz"
ARMS = ("full-batch", "prefix-batch", "oneshot-prefix-batch")


def digest(value):
    return sha256(value).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sources():
    paths = {name: BASE / name for name in ("lowcopy.py", "protocol.json", "design-lock.json", "execution-lock.json",
                                           "fixture.json", "fixture-admission.json")}
    paths.update({"ancestor-native.py": ANCESTOR / "native.py", "ancestor-protocol.json": ANCESTOR / "protocol.json"})
    for name, sha in read(paths["execution-lock.json"])["files"].items():
        require(digest(paths[name].read_bytes()) == sha, f"Frozen source mismatch for {name}")
    plan = read(paths["protocol.json"])
    previous = PREVIOUS / "execution-lock.json"
    require(digest(previous.read_bytes()) == plan["source"]["parent_warm_execution_lock_sha256"]
            and read(previous)["files"]["panel.py"] == digest((PREVIOUS / "panel.py").read_bytes()),
            "Ancestor timing sampler closure changed")
    require(digest(paths["protocol.json"].read_bytes()) == read(paths["design-lock.json"])["protocol_sha256"],
            "Frozen plan mismatch")
    return paths, plan


def exact_readout(table):
    return set(table) == {"original_vs_full", "oneshot_vs_full", "oneshot_vs_original"} and all(
        v == {"bits_equal": 8, "decision_or_tie_changes": 0} for v in table.values()
    )


def audit_fixture(lock):
    data, seal = read(BASE / "fixture.json"), read(BASE / "fixture-admission.json")
    require(data["execution_lock_sha256"] == seal["execution_lock_sha256"] == lock, "Fixture lock mismatch")
    require(seal["fixture_sha256"] == digest((BASE / "fixture.json").read_bytes()), "Generated receipt changed")
    require(data["timing_measurements"] == data["natural_inputs_or_gold_files_opened"] == 0, "Incorrect fixture scope")
    states = data["raw_cache"]
    require(len(states) == 18 and sum(x["logical_BF16_elements"] for x in states) == 3643392, "Generated cache grid changed")
    require(all(not r["different_elements"] and r["offsets_exact"] and
                r["active_storage_has_no_spare_capacity"] and r["second_update_rejected"] for r in states),
            "Raw cache equivalence changed")
    gen = data["generated_readout"]
    require([r["added_shared_prefix_tokens"] for r in gen] == [0, 256, 512]
            and all(exact_readout(r["readout"]) for r in gen), "Generated model bit parity changed")
    require(data["raw_cache_exact"] and data["generated_readout_exact"]
            and data["natural_admitted"] and seal["natural_admitted"], "Generated admission mismatch")


def audit_timing(report, plan, lock):
    require(report["execution_lock_sha256"] == lock and report["old_score_or_gold_files_opened"] == 0,
            "Timing scope mismatch")
    require(all(report["runtime"][name] == expected for name, expected in plan["source"]["framework_versions"].items()),
            "Framework environment mismatch")
    receipt = report["natural_receipt"]
    require(receipt["natural_quartets"] == 12 and receipt["natural_presentations"] == 48
            and receipt["prototype_pair_excluded"] and receipt["previous_timing_pairs_excluded"] == 12
            and receipt["old_score_or_gold_files_opened"] == 0, "Private panel receipt mismatch")
    require(receipt["generated_fixture_sha256"] == digest((BASE / "fixture.json").read_bytes()), "Natural timing gate mismatch")
    natural, generated = report["natural_timing"], report["generated_timing"]
    require(len(natural) == 12 and len(generated) == 3, "Missing timing observations")
    for row in natural + generated:
        timings = row["wall_and_peak_records"]
        require(all(len(timings[arm]) == 8 for arm in ARMS), "Missing matched blocks")
        require(all(exact_readout(x) for x in [row["warm_readout_checks"], *row["paired_readout_checks"]])
                and len(row["paired_readout_checks"]) == 8 and row["exact"], "Paired choice or bit mismatch")
        repeats = [r["same_arm_repeat"] for arm in ARMS for r in timings[arm]]
        require(all(x == {"bits_equal": 8, "decision_or_tie_changes": 0} for x in repeats), "Repeatability mismatch")
        for kind, field in (("peak", "active_peak_increment_bytes"), ("elapsed", "seconds")):
            ratios = [a[field] / b[field] for a, b in zip(timings[ARMS[2]], timings[ARMS[1]])]
            require(ratios == row[f"paired_{kind}_ratios"] and median(ratios) == row[f"median_{kind}_ratio"],
                    "Paired numerical readback mismatch")
    for kind, limit in (("peak", .85), ("elapsed", 1.10)):
        values = [r[f"median_{kind}_ratio"] for r in natural]
        require(median(values) == report[f"natural_median_{kind}_ratio"], "Natural paired median mismatch")
        label = "memory" if kind == "peak" else "elapsed"
        require(sum(x <= limit for x in values) == report[f"natural_quartets_passing_{label}"] == 12, "Natural threshold mismatch")
    require(report["adoption"] and report["gates"] == {"exact": True, "memory": True, "time": True}, "Gate result mismatch")


def main():
    _, plan = sources()
    manifest = read(BASE / "publication-manifest.json")
    for name, sha in manifest["source_sha256"].items():
        require(digest((BASE / name).read_bytes()) == sha, f"Package source mismatch for {name}")
    packed = RESULT.read_bytes()
    require(digest(packed) == manifest["compressed_sha256"], "Compressed timing result mismatch")
    raw = gzip.decompress(packed)
    lock = digest((BASE / "execution-lock.json").read_bytes())
    context = read(BASE / "run-context.json")
    require(digest(raw) == manifest["expanded_sha256"] == context["timing_aggregate_sha256"]
            and context["execution_lock_sha256"] == lock, "Timing receipt source mismatch")
    require(context["case_or_model_material_in_release"] == context["labels_or_original_predictions_read"] == 0,
            "Data release scope changed")
    audit_fixture(lock)
    audit_timing(json.loads(raw), plan, lock)
    print("Generated cache bits, clean timing, memory and natural gate verified.")


if __name__ == "__main__":
    main()
