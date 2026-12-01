"""Verify one completed E155 run without printing per-question data."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from struct import pack, unpack


ROUTES = ("full", "batch", "recompute", "shared")
CONTRASTS = (("shared", "recompute"), ("shared", "batch"), ("shared", "full"),
             ("batch", "full"), ("recompute", "full"))
MAX_KEYS = ("max_abs_logit_difference", "max_abs_aligned_pooled_margin_difference")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def number(bits):
    return unpack(">f", pack(">I", bits))[0]


def sign(x):
    return (x > 0) - (x < 0)


def difference(left, right):
    assert len(left) == len(right) and len(left) > 0 and len(left) % 2 == 0
    changes = Counter(dict.fromkeys((
        "view_sign_or_tie_changes", "view_tie_status_changes", "pooled_sign_or_tie_changes",
        "pooled_tie_status_changes", "raw_different", "raw_values", "views", "paired_claims"), 0))
    changes["views"] = len(left)
    changes["paired_claims"] = len(left) // 2
    max_logit, max_pooled = 0.0, 0.0
    pair = []
    for lrow, rrow in zip(left, right):
        assert len(lrow) == len(rrow) == 2
        lvals = [number(element) for element in lrow]
        rvals = [number(element) for element in rrow]
        assert all(math.isfinite(x) for x in lvals + rvals)
        for one, two, x, y in zip(lrow, rrow, lvals, rvals):
            changes["raw_different"] += one != two
            changes["raw_values"] += 1
            max_logit = max(max_logit, abs(x-y))
        lscore = lvals[0] - lvals[1]
        rscore = rvals[0] - rvals[1]
        changes["view_sign_or_tie_changes"] += sign(lscore) != sign(rscore)
        changes["view_tie_status_changes"] += (lscore == 0) != (rscore == 0)
        pair.append((lscore, rscore))
        if len(pair) == 2:
            lm = (pair[0][0] - pair[1][0]) / 2
            rm = (pair[0][1] - pair[1][1]) / 2
            changes["pooled_sign_or_tie_changes"] += sign(lm) != sign(rm)
            changes["pooled_tie_status_changes"] += (lm == 0) != (rm == 0)
            max_pooled = max(max_pooled, abs(lm-rm))
            pair.clear()
    return dict(changes, max_abs_logit_difference=max_logit,
                max_abs_aligned_pooled_margin_difference=max_pooled)


def verify_panel(data, received, tables, repeats, viewpoints):
    numeric = [dict() for _ in range(2)]
    assert set(data) == {"raw_bits", "timings"}
    assert set(data["raw_bits"]) == {f"{q}:{i}" for q in range(repeats + 1) for i in range(tables)}
    assert set(data["timings"]) == {str(i) for i in range(tables)}
    for label, raw in data["raw_bits"].items():
        assert set(raw) == set(ROUTES)
        phase = int(int(label.split(":")[0]) > 0)
        for a, b in CONTRASTS:
            key = f"{a}_vs_{b}"
            current = numeric[phase].setdefault(key, {})
            for field, value in difference(raw[a], raw[b]).items():
                if field in MAX_KEYS:
                    current[field] = max(current.get(field, 0.0), value)
                else:
                    current[field] = current.get(field, 0) + value
    assert numeric == [received["numerical_warm"], received["numerical_measured"]]
    assert all(x["views"] == viewpoints for x in numeric[0].values())
    assert all(x["views"] == repeats * viewpoints for x in numeric[1].values())
    for table in data["timings"].values():
        assert set(table) == set(ROUTES)
        for repeats_data in table.values():
            assert len(repeats_data) == repeats
            assert all(set(cell) == {"ns", "peak_incremental_bytes"} and
                       all(type(v) is int and v > 0 for v in cell.values()) for cell in repeats_data)


def check_performance(data, received):
    timing = received["time_and_memory"]
    for field, absolute, contrast_field in (
        ("ns", "median_per_table_ns", "synced_time"),
        ("peak_incremental_bytes", "median_per_table_incremental_peak_bytes", "incremental_peak"),
    ):
        rows = [{r: median(d[field] for d in table[r]) for r in ROUTES}
                for table in data["timings"].values()]
        assert timing["absolute"][absolute] == {r: median(row[r] for row in rows) for r in ROUTES}
        for a, b in CONTRASTS:
            stats = timing["contrasts"][f"{a}_vs_{b}"][contrast_field]
            center = median(row[a] / row[b] for row in rows)
            assert center == stats["median_ratio"]
            assert 1 - center == stats["median_speed_or_memory_gain"]


def check(run):
    summary = read(run / "summary.json")
    admission = read(run / "commissioning-admission.json")
    generated = read(run / "gpu-generated-check.json")
    c = run / "commissioning-private-bits-and-timings.json"
    h = run / "held-private-bits-and-timings.json"
    assert generated["passed"] and admission["approved"] and not admission["held_inputs_deserialized"]
    assert digest(run / "commissioning-admission.json") == summary["commissioning_admission_sha256"]
    assert digest(c) == admission["commissioning_private_commitment"]
    assert digest(h) == summary["held_raw_bits_commitment"]
    assert summary["no_accuracy_metric_or_labels"]
    verify_panel(read(c), admission, 16, 1, 284)
    held = read(h)
    verify_panel(held, summary, 48, 4, 762)
    check_performance(held, summary)
    primary = summary["numerical_measured"]["shared_vs_recompute"]
    fidelity = not any(primary[k] for k in
                       ("raw_different", "view_sign_or_tie_changes", "pooled_sign_or_tie_changes"))
    assert summary["quality_same_cut_raw_passed"] == fidelity
    time = summary["time_and_memory"]["contrasts"]["shared_vs_recompute"]["synced_time"]
    assert summary["primary_speed_fidelity_gate_passed"] == (
        fidelity and time["median_speed_or_memory_gain"] >= 0.1 and time["paired_95pct_reduction"][0] > 0)
    return {"summary_sha256": digest(run / "summary.json"), "commissioning_sha256": digest(c),
            "held_sha256": digest(h), "commissioning_tables": 16, "held_tables": 48,
            "contrasts_per_split": len(CONTRASTS), "checks": [
                "raw commitments before use", "independent scalar bits, signs, ties, and maxima",
                "both cohorts, measured and warm", "absolute medians and paired central reductions",
                "declared primary gate against result"], "passed": True}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.run), sort_keys=True))
