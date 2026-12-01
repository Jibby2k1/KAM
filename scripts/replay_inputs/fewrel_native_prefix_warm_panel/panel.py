#!/usr/bin/env python3
"""Freeze a blind natural quartet panel and time the unchanged MLX prefix routes."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import importlib.util
import json
import os
from pathlib import Path
from statistics import median

import numpy as np


BASE = Path(__file__).resolve().parent
PARENT = BASE.parent / "native_prefix_reader"
PAIRS = PARENT / "native-v1/blind-case-pairs.json"
INPUT_LOCK = PARENT / "native-v1/input-lock.json"
SOURCE = BASE / "ancestor-native.py"
PROTOCOL = BASE / "ancestor-protocol.json"
PANEL = BASE / "panel.private.json"
RECEIPT = BASE / "panel-receipt.json"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def dump_new(path, value):
    with path.open("x") as out:
        out.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def verified_input():
    planfile = BASE / "protocol.json"
    expected = read(BASE / "design-lock.json")["protocol_sha256"]
    require(digest(planfile) == expected, "prospective protocol closure does not match")
    plan = read(planfile)
    source = plan["source"]
    for key, path in (("reader_code_sha256", SOURCE), ("reader_protocol_sha256", PROTOCOL),
                      ("blind_pairs_sha256", PAIRS), ("pair_input_lock_sha256", INPUT_LOCK)):
        require(digest(path) == source[key], "pinned source or blind inputs do not match")
    lock = read(INPUT_LOCK)
    require(lock["sha256"] == source["blind_pairs_sha256"]
            and lock["protocol"] == source["reader_protocol_sha256"]
            and lock["reader_code_sha256"] == source["reader_code_sha256"], "pinned pair input lock is inconsistent")
    cases = read(PAIRS)
    require(len(cases) == 8
            and all(len(cells) == lock["pairs_per_family"] == 24 for cells in cases.values()), "natural reader pool changed")
    return plan, expected, cases


def build_panel(plan, cases):
    sample = plan["sample"]
    salt = sample["hash_salt"]
    proto_pair = cases["creation-anonymized"][0]["pair"]

    def order(domain, *parts):
        return sha256("|".join((salt, domain, *parts)).encode()).digest()

    coordinates = []
    selected_ids = set()
    row_ids = set()
    counts = {}
    for family in sample["families"]:
        a, b = cases[f"{family}-anonymized"], cases[f"{family}-literal"]
        a_pos = {entry["pair"]: i for i, entry in enumerate(a)}
        b_pos = {entry["pair"]: i for i, entry in enumerate(b)}
        require(len(a_pos) == len(a) == len(b_pos) == len(b) and set(a_pos) == set(b_pos),
                "sealed prompt variants disagree on blind pair membership")
        available = set(a_pos) - {proto_pair}
        chosen = sorted(available, key=lambda pid: (order("pair", family, pid), pid))[:sample["per_family"]]
        require(len(chosen) == sample["per_family"] and selected_ids.isdisjoint(chosen), "duplicate blind pair")
        selected_ids.update(chosen)
        anon = set(sorted(chosen, key=lambda pid: (order("variant", family, pid), pid))[:sample["per_variant_in_each_family"]])
        counts[family] = {"anonymized": 0, "literal": 0}
        for pid in chosen:
            variant = "anonymized" if pid in anon else "literal"
            group = min((0, 1), key=lambda g: order("source-quartet", family, pid, str(g)))
            pair_a, pair_b = a[a_pos[pid]], b[b_pos[pid]]
            require(len(pair_a["groups"]) == len(pair_b["groups"]) == 2, "sealed source group cardinality changed")
            ids = {item["id"] for item in pair_a["groups"][group]}
            require(len(ids) == len(pair_a["groups"][group]) == len(pair_b["groups"][group]) == 4
                    and ids == {item["id"] for item in pair_b["groups"][group]}
                    and row_ids.isdisjoint(ids), "natural quartet row overlap or prompt variants disagree")
            row_ids.update(ids)
            coordinates.append({"family": family, "variant": variant,
                                "pair_position": a_pos[pid] if variant == "anonymized" else b_pos[pid],
                                "group_position": group})
            counts[family][variant] += 1
    require(len(coordinates) == len(selected_ids) == sample["natural_quartets"] == 12
            and len(row_ids) == 48 and proto_pair not in selected_ids, "registered natural panel failed")
    return coordinates, counts


def seal():
    plan, commitment, cases = verified_input()
    selected, counts = build_panel(plan, cases)
    dump_new(PANEL, selected)
    dump_new(RECEIPT, {
        "panel_sha256": digest(PANEL), "protocol_sha256": commitment,
        "blind_source_sha256": plan["source"]["blind_pairs_sha256"],
        "natural_quartets": len(selected), "unique_blind_pairs": len(selected), "unique_presentations": len(selected)*4,
        "family_and_variant_counts": counts, "prototype_pair_source_quartets_and_variants_excluded": True,
        "natural_output_files_opened_for_selection": 0, "gold_label_files_opened_for_selection": 0,
    })
    print("Locked 12 distinct natural quartets and their 48 blind presentations.")


def source_module():
    spec = importlib.util.spec_from_file_location("frozen_native_ancestor", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PATH = PROTOCOL
    return module


def decisions(before, actual):
    require(before.shape == actual.shape == (4, 2)
            and before.dtype == actual.dtype == np.float32
            and np.isfinite(before).all() and np.isfinite(actual).all(), "nonfinite or wrong projection output")
    r, a = np.sign(before[:, 0] - before[:, 1]), np.sign(actual[:, 0] - actual[:, 1])
    return int(np.count_nonzero(r != a))


def warm(runner, module, cases, selected):
    jobs = []
    for cell in selected:
        pair = cases[f"{cell['family']}-{cell['variant']}"][cell["pair_position"]]
        quartet = pair["groups"][cell["group_position"]]
        inputs = [x[0] for x in runner.encode(quartet, cell["variant"])]
        prefix = module.common_prefix(inputs)
        full = runner.score(inputs, "full-batch")
        cached = runner.score(inputs, "prefix-batch")
        whole_head = runner.read(inputs, full_reference=True)
        jobs.append({
            "inputs": inputs, "reference": full, "prefix": prefix,
            "warm_prefix_decision_mismatches": decisions(full, cached),
            "full_head_decision_mismatches": decisions(full, whole_head),
            "full_head_bit_equal_A_B_elements": int(np.count_nonzero(full.view(np.uint32) == whole_head.view(np.uint32))),
        })
    return jobs


def time_panel(model, output):
    plan, commitment, cases = verified_input()
    lock = read(BASE / "execution-lock.json")
    for name, checksum in lock["files"].items():
        require(digest(BASE / name) == checksum, "frozen code, panel, or sample receipt changed")
    expected, _ = build_panel(plan, cases)
    selected = read(PANEL)
    receipt = read(RECEIPT)
    require(selected == expected and receipt["panel_sha256"] == digest(PANEL)
            and receipt["protocol_sha256"] == commitment, "sealed natural sample does not reproduce")
    require(os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1",
            "use the verified offline environment")
    module = source_module()
    runner = module.Runner(model)
    require(runner.runtime["device"] == "Apple Metal", "registered metal runtime changed")
    require(all(runner.runtime[key] == value for key, value in lock["runtime_metadata"].items()),
            "locked framework runtime changed")
    jobs = warm(runner, module, cases, selected)
    cfg = plan["execution"]
    arms = cfg["arms"]
    logs = [{arm: [] for arm in arms} for _ in jobs]
    rng = np.random.default_rng(cfg["order_seed"])
    for _ in range(cfg["blocks"]):
        for qi in rng.permutation(len(jobs)):
            job = jobs[qi]
            for arm in rng.permutation(arms):
                actual, trace = runner.timed(job["inputs"], arm)
                logs[qi][arm].append(trace | {
                    "decision_mismatches": decisions(job["reference"], actual),
                })
    result_rows = []
    for qi, (cell, job, timings) in enumerate(zip(selected, jobs, logs, strict=True)):
        a, b = (timings[arm] for arm in arms)
        ratios = [y["seconds"] / x["seconds"] for x, y in zip(a, b, strict=True)]
        blocks = sum(x <= .85 for x in ratios)
        result_rows.append({
            "anonymous_quartet_ordinal": qi, "family": cell["family"], "variant": cell["variant"],
            "paired_prefix_over_full_ratios": ratios, "paired_median_prefix_over_full_ratio": median(ratios),
            "registered_blocks_under_point_85": blocks,
            "individual_speed_gate": median(ratios) <= .85 and blocks >= 6,
            "warm_prefix_decision_mismatches": job["warm_prefix_decision_mismatches"],
            "full_head_decision_mismatches": job["full_head_decision_mismatches"],
            "full_head_bit_equal_A_B_elements": job["full_head_bit_equal_A_B_elements"],
            "timing_blocks_by_arm": timings,
            "median_seconds_by_arm": {arm: median(t["seconds"] for t in values) for arm, values in timings.items()},
            "median_active_peak_increment_bytes": {
                arm: median(t["active_peak_increment_bytes"] for t in values) for arm, values in timings.items()
            },
            "maximum_active_peak_increment_bytes": {
                arm: max(t["active_peak_increment_bytes"] for t in values) for arm, values in timings.items()
            },
        })
    median_ratio = median(r["paired_median_prefix_over_full_ratio"] for r in result_rows)
    crossing = sum(row["individual_speed_gate"] for row in result_rows)
    decision_changes = sum(row["warm_prefix_decision_mismatches"] + row["full_head_decision_mismatches"]
                           + sum(b["decision_mismatches"] for records in row["timing_blocks_by_arm"].values() for b in records)
                           for row in result_rows)
    lengths = [len(seq) for job in jobs for seq in job["inputs"]]
    report = {
        "execution_lock_sha256": digest(BASE / "execution-lock.json"),
        "protocol_sha256": commitment, "frozen_blind_panel": receipt,
        "runtime": runner.runtime, "arm_scope": cfg["closure"], "memory_scope": cfg["memory"],
        "total_unique_natural_presentations": len(lengths),
        "aggregate_token_length_diagnostics": {
            "minimum_prompt_tokens": min(lengths), "median_prompt_tokens": median(lengths), "maximum_prompt_tokens": max(lengths),
            "median_shared_prefix_tokens": median(job["prefix"] for job in jobs),
        },
        "per_quartet": result_rows,
        "panel_equal_quartet_weight_median_ratio": median_ratio,
        "quartets_clearing_prespecified_speed_gate": crossing,
        "exact_decision_and_tie_gate": decision_changes == 0,
        "last_hidden_head_check_bit_equal_elements": sum(x["full_head_bit_equal_A_B_elements"] for x in result_rows),
        "last_hidden_head_check_total_elements": len(lengths) * 2,
        "natural_prefix_adoption_gate": decision_changes == 0 and crossing >= 9 and median_ratio <= .85,
        "labels_or_original_score_outputs_read": 0,
    }
    dump_new(output, report)
    print(json.dumps({
        "quartets": len(jobs), "decision_changes": decision_changes,
        "panel_median_ratio": median_ratio, "qualifying_quartets": crossing,
        "adoption": report["natural_prefix_adoption_gate"],
    }, sort_keys=True))


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("seal", "validate", "time"))
    cli.add_argument("--model", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.phase == "seal":
        seal()
    elif args.phase == "validate":
        plan, checksum, cases = verified_input()
        expected, counts = build_panel(plan, cases)
        report = read(RECEIPT)
        require(expected == read(PANEL) and report["panel_sha256"] == digest(PANEL)
                and report["protocol_sha256"] == checksum and counts == report["family_and_variant_counts"],
                "sealed sample bytes or counts changed")
        print("Independent hash-only panel reconstruction passed.")
    else:
        require(args.model and args.output, "declare model and output path")
        time_panel(args.model, args.output)


if __name__ == "__main__":
    main()
