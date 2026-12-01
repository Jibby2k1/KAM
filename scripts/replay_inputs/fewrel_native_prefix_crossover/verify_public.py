#!/usr/bin/env python3
"""Verify the frozen generated-only admission failure and exact source closure."""

import gzip
from hashlib import sha256
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
PRIOR = BASE.parent / "fewrel_native_prefix_lowcopy"
ANCESTOR = BASE.parent / "fewrel_native_prefix"
WARM = BASE.parent / "fewrel_native_prefix_warm_panel"
RESULTS = BASE.parents[2] / "results/general_benchmarks_evidence_loss"
RESULT = RESULTS / "ld-fewrel-native-prefix-crossover-admission.json"
PRIOR_RESULT = RESULTS / "ld-fewrel-native-prefix-lowcopy.json.gz"


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked_sources():
    source = {name: BASE / name for name in ("crossover.py", "protocol.json", "design-lock.json", "execution-lock.json")}
    execution = read(source["execution-lock.json"])
    for name, expected in execution["files"].items():
        require(digest(source[name].read_bytes()) == expected, "Generated experiment source mismatch")
    plan = read(source["protocol.json"])
    require(read(source["design-lock.json"])["protocol_sha256"] == digest(source["protocol.json"].read_bytes()),
            "Prospective protocol mismatch")
    earlier = {name: PRIOR / name for name in ("lowcopy.py", "protocol.json", "design-lock.json", "execution-lock.json", "fixture.json")}
    earlier.update({"ancestor-native.py": ANCESTOR / "native.py", "ancestor-protocol.json": ANCESTOR / "protocol.json"})
    for name, expected in read(earlier["execution-lock.json"])["files"].items():
        require(digest(earlier[name].read_bytes()) == expected, "Earlier low-copy closure mismatch")
    for key, name in (("lowcopy_source_sha256", "lowcopy.py"), ("lowcopy_protocol_sha256", "protocol.json"),
                      ("lowcopy_execution_lock_sha256", "execution-lock.json"), ("lowcopy_generated_fixture_sha256", "fixture.json")):
        require(digest(earlier[name].read_bytes()) == plan["ancestor"][key], "Pinned low-copy input mismatch")
    warm = {name: WARM / name for name in ("panel.py", "execution-lock.json")}
    require(digest(warm["execution-lock.json"].read_bytes()) ==
            read(earlier["protocol.json"])["source"]["parent_warm_execution_lock_sha256"], "Warm predecessor lock mismatch")
    require(digest(warm["panel.py"].read_bytes()) == read(warm["execution-lock.json"])["files"]["panel.py"],
            "Warm predecessor helper mismatch")
    parent_result = gzip.decompress(PRIOR_RESULT.read_bytes())
    require(digest(parent_result) == plan["ancestor"]["lowcopy_timing_aggregate_sha256"], "Ancestor timing receipt mismatch")
    return source, earlier, warm, parent_result, plan


def audit(report, plan):
    require(report["execution_lock_sha256"] == digest((BASE / "execution-lock.json").read_bytes()),
            "Generated run code mismatch")
    require(not report["warm_admission"] and report["timed_cells"] == report["natural_inputs_read"] == 0,
            "Generated stopped-admission receipt changed")
    raw = report["raw_cache_boundary"]
    require(len(raw) == 6 and sum(r["raw_elements"] for r in raw) == 1089536
            and all(r["position_and_active_capacity_exact"] and not r["raw_changes_to_repeated"]
                    and r["raw_changes_to_pinned_oneshot_when_batch4"] in (None, 0) for r in raw),
            "Raw K/V closure mismatch")
    cells = report["verification_only"]
    require([{k: row[k] for k in ("batch", "shared_tokens", "total_tokens")} for row in cells] == plan["cells"],
            "Verification cells no longer match the locked design")
    warm = [row["warm"] for row in cells]
    require(sum(row["AB_bits_equal"] for row in warm) == 40 and sum(row["AB_elements"] for row in warm) == 72,
            "Raw A/B bit counts changed")
    require(sum(row["AB_bits_equal"] == row["AB_elements"] for row in warm) == 2
            and sum(row["choice_or_tie_changes"] for row in warm) == 0, "Strict gate failure counts changed")


def main():
    _, _, _, _, plan = checked_sources()
    manifest = read(BASE / "publication-manifest.json")
    for name, expected in manifest["source_sha256"].items():
        require(digest((BASE / name).read_bytes()) == expected, f"Released source mismatch for {name}")
    require(digest(RESULT.read_bytes()) == manifest["aggregate_sha256"], "Generated receipt bytes changed")
    audit(read(RESULT), plan)
    print("Generated K/V parity, A/B bit mismatch, and zero timed cells verified.")


if __name__ == "__main__":
    main()
