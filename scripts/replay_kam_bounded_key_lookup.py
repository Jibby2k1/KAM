#!/usr/bin/env python3
"""Verify the paired bounded-store timings and reconstruct the CPU job stage."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from statistics import median
import json


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "scripts/replay_inputs/bounded_lookup"
RESULTS = ROOT / "results/general_benchmarks_evidence_loss"
PREFIX = "ld-bounded-key-lookup-"
STAGE_SHA = "b495b8610ff2c30fd431c8b4a959f4097ad5c353632d600cf9e50163c574c0c2"
BASE = {
    "debian_revision_codec.py": "debian_revision_bounded_codec/debian_revision_codec.py",
    "delete_adapter.py": "debian_revision_delete_v2/delete_adapter.py",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprints(file):
    return {name: value for value, name in (line.split() for line in file.read_text().splitlines())}


def stage_sources():
    receipt = INPUTS / "stage.sha256"
    assert digest(receipt) == STAGE_SHA
    fingerprints_by_name = fingerprints(receipt)
    pinned = {}
    for name, value in fingerprints_by_name.items():
        source = INPUTS.parent / BASE[name] if name in BASE else INPUTS / name
        assert digest(source) == value
        pinned[name] = source
    pinned[receipt.name] = receipt
    return pinned


def prepare(destination):
    pins = stage_sources()
    destination.mkdir(parents=True, exist_ok=False)
    for name, source in pins.items():
        out = destination / name
        out.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, out)


def record(suffix):
    return RESULTS / (PREFIX + suffix)


def audit_timing(platform, candidate):
    arm_dir = INPUTS / candidate
    protocol_path = arm_dir / ("protocol.json" if platform == "epyc" else "arm64-protocol.json")
    spec = json.loads(protocol_path.read_bytes())
    measurement = record(f"{platform}-{candidate}.json")
    report = json.loads(measurement.read_bytes())
    assert report["protocol_sha256"] == digest(protocol_path)
    assert report["source_sha256"] == digest(arm_dir / "locator_probe.py")
    assert report["v1_source_sha256"] == digest(INPUTS.parent / BASE["debian_revision_codec.py"])
    assert report["adapter_source_sha256"] == digest(INPUTS.parent / BASE["delete_adapter.py"])
    assert report["fidelity_gate_passed"]
    assert report["tested_stepwise_state_comparisons"] == (
        spec["events_per_block"] * len(spec["seeds"]) * len(spec["row_capacities"])
    )
    rows = report["rows"]
    expected = {(size, seed, mode) for size in spec["row_capacities"]
                for seed in spec["seeds"] for mode in spec["modes"]}
    assert len(rows) == len(expected)
    assert {(row["capacity"], row["seed"], row["mode"]) for row in rows} == expected
    for row in rows:
        assert len(row["timings_ns"]) == spec["paired_blocks_per_cell"]
        pairs = [(block["DeleteEnabledStore"], block["BufferSearchStore"]) for block in row["timings_ns"]]
        gains = [(before - after) / before for before, after in pairs]
        middle = median(gains)
        deviation = median(abs(value - middle) for value in gains)
        positive = sum(value > 0 for value in gains)
        assert (middle, deviation, positive) == (row["median_fraction_saving"], row["paired_mad"], row["positive_blocks"])
        assert row["speed_pass"] == (positive >= 10 and middle > max(.05, 2 * deviation))
        for index, arm in enumerate(("reference", "candidate")):
            assert row[f"{arm}_median_us_per_event"] == median(pair[index] for pair in pairs) / spec["events_per_block"] / 1e3
    main = [row for row in rows if row["capacity"] == 131]
    assert report["primary_speed_gate_passed"] == all(row["speed_pass"] for row in main)
    gains = [row["median_fraction_saving"] for row in main]
    return {"source_sha256": digest(measurement), "exact_state_checks": report["tested_stepwise_state_comparisons"],
            "speed_gate_passed": report["primary_speed_gate_passed"], "paired_savings_range": [min(gains), max(gains)],
            "minimum_positive_blocks": min(row["positive_blocks"] for row in main),
            "environment": report["environment"]}


def audit_natural_timing():
    measurement = record("fit-dev-timing.json")
    report = json.loads(measurement.read_bytes())
    source = INPUTS / "natural_fit_development"
    spec = json.loads((source / "protocol.json").read_bytes())
    assert report["source_sha256"] == digest(source / "run.py")
    assert report["protocol_sha256"] == digest(source / "protocol.json")
    assert set(report["rows"]) == set(spec["roles"]) == {"fit", "development"}
    assert report["exact_stepwise_receipts_and_state_checks"] == {
        role: spec["case_count_per_role"] * len(spec["views"]) * 132 for role in spec["roles"]
    }
    gates, ranges = [], []
    for mode_outcomes in report["rows"].values():
        assert set(mode_outcomes) == set(spec["modes"])
        for result in mode_outcomes.values():
            pairs = result["paired_blocks"]
            assert len(pairs) == spec["paired_blocks"]
            savings = {kind: [(sample["DeleteEnabledStore"][kind] - sample["BufferSearchStore"][kind])
                              / sample["DeleteEnabledStore"][kind] for sample in pairs] for kind in ("wall_ns", "cpu_ns")}
            assert result["median_savings"] == {k: median(v) for k, v in savings.items()}
            positive = sum(value > 0 for value in savings["wall_ns"])
            assert result["positive_wall_blocks"] == positive
            assert result["gate_passed"] == (positive == len(pairs) and median(savings["wall_ns"]) > .2)
            gates.append(result["gate_passed"])
            ranges.append(result["median_savings"]["wall_ns"])
    assert report["all_role_and_mode_gates_passed"] == all(gates)
    return {"source_sha256": digest(measurement), "gate_passed": all(gates),
            "paired_wall_savings_range": [min(ranges), max(ranges)],
            "exact_write_checks": sum(report["exact_stepwise_receipts_and_state_checks"].values())}


def verify():
    stage_sources()
    for name, value in fingerprints(INPUTS / "hpg-output.sha256").items():
        assert digest(record(f"epyc-{name}")) == value
    receipt = record("epyc-scheduling.txt")
    header, line = receipt.read_text().splitlines()
    assert header.split("|") == ["JobID", "Partition", "Account", "State", "ExitCode", "Elapsed", "NodeList", "AllocTRES"]
    job, partition, account, state, code, elapsed, node, resources = line.split("|")
    assert (job, partition, account, state, code) == ("53645852", "hpg-turin", "uf-sps", "COMPLETED", "0:0")
    assert "cpu=1" in resources.split(",") and "gres/gpu" not in resources
    return {"protocol": "kam-bounded-key-lookup-timing-audit-v1", "hpg_stage_sha256": STAGE_SHA,
            "hpg": {"job": job, "account": account, "partition": partition, "wall_time": elapsed,
                    "node": node, "cpu_count": 1, "gpu_count": 0, "scheduling_sha256": digest(receipt)},
            "generated": {platform: {arm: audit_timing(platform, arm) for arm in ("padded", "short")}
                          for platform in ("arm64", "epyc")},
            "canonical_fit_development_timing": audit_natural_timing()}


def main():
    if not __debug__:
        raise RuntimeError("the verifier requires assertions")
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    verify_mode = modes.add_parser("verify")
    verify_mode.add_argument("--output", type=Path)
    prepare_mode = modes.add_parser("prepare")
    prepare_mode.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.destination)
    else:
        content = json.dumps(verify(), indent=2, sort_keys=True) + "\n"
        if args.output is None:
            print(content, end="")
        else:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(content)


if __name__ == "__main__":
    main()
