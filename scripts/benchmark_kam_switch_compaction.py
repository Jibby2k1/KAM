#!/usr/bin/env python3
"""Measure the exact future-hypothesis compaction on CPU."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from kam.data import markov_switching, markov_switching_compact
from kam.data.markov_switching import draw, weighted_switch_predictive
from kam.data.markov_switching_compact import compact_switch_predictive
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-switch-compaction-v1"
SIZES = ((32, 64), (384, 64), (32, 192), (384, 192), (32, 384))
SEEDS = tuple(range(579103, 579111))
SWITCHES = tuple(range(32, 97))
LIMIT = 1e-12
PASSES = 3
STRATEGIES = {"enumerated": weighted_switch_predictive, "compacted": compact_switch_predictive}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def view(case, seed):
    count, width = case
    # The source can switch after a short view ends. The filter sees only the prefix.
    sample = draw(seed, count, max(width, 128), 8, .5, SWITCHES)
    return sample.symbols[:, :width]


def freeze(work):
    selected = {f"{n}-{w}": [sha256(view((n, w), seed).astype("<i8").tobytes()).hexdigest()
                             for seed in SEEDS] for n, w in SIZES}
    write_json(work / "ld-switch-compaction-manifest.json", {"protocol": PROTOCOL,
               "source_sha256": digest(Path(__file__)), "old_sha256": digest(Path(markov_switching.__file__)),
               "new_sha256": digest(Path(markov_switching_compact.__file__)), "fixtures": selected,
               "shapes": SIZES, "seeds": SEEDS, "repeats": PASSES, "absolute_tolerance": LIMIT,
               "primary_shape": "384-64", "primary_min_relative_speed": .20})


def run(work):
    manifest = work / "ld-switch-compaction-manifest.json"
    lock = read(manifest)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    assert lock["old_sha256"] == digest(Path(markov_switching.__file__))
    assert lock["new_sha256"] == digest(Path(markov_switching_compact.__file__))
    results = {}
    for count, width in SIZES:
        rows = []
        for i, seed in enumerate(SEEDS):
            x = view((count, width), seed)
            assert sha256(x.astype("<i8").tobytes()).hexdigest() == lock["fixtures"][f"{count}-{width}"][i]
            output = {k: v(x, 8, .5, SWITCHES) for k, v in STRATEGIES.items()}
            max_abs = [float(np.max(np.abs(a - b))) for a, b in zip(output["enumerated"], output["compacted"], strict=True)]
            assert max(max_abs) <= LIMIT
            timings = {k: [] for k in STRATEGIES}
            for pass_no in range(PASSES):
                order = tuple(STRATEGIES)
                for label in order if (pass_no + i) % 2 == 0 else order[::-1]:
                    start = perf_counter()
                    STRATEGIES[label](x, 8, .5, SWITCHES)
                    timings[label].append(perf_counter() - start)
            rows.append({"max_absolute": max_abs, "seconds": timings})
        result = {}
        for measure, items in (("enumerated", len(SWITCHES) + 1),
                                ("compacted", 1 + sum(t < width for t in SWITCHES))):
            result[measure] = {"count_state_bytes": count * items * 8 * 8 * 8,
                               "seconds": [r["seconds"][measure] for r in rows]}
        results[f"{count}-{width}"] = {"arms": result, "maximum_absolute_error": [r["max_absolute"] for r in rows]}
    cpuinfo = Path("/proc/cpuinfo").read_text()
    device = next((s.split(":", 1)[1].strip() for s in cpuinfo.splitlines() if s.startswith("model name")), "CPU")
    write_json(work / "ld-switch-compaction-results.json", {"protocol": PROTOCOL, "manifest_sha256": digest(manifest),
               "processor": device, "numpy": np.__version__, "results": results})


def summary(work, output):
    f = work / "ld-switch-compaction-manifest.json"
    p = work / "ld-switch-compaction-results.json"
    manifest, report = read(f), read(p)
    assert report["protocol"] == PROTOCOL and report["manifest_sha256"] == digest(f)
    assert manifest["source_sha256"] == digest(Path(__file__))
    rng = np.random.default_rng(SEEDS[0])
    draws = rng.integers(len(SEEDS), size=(10000, len(SEEDS)))
    cells = {}
    for shape, record in report["results"].items():
        a, b = (np.median(record["arms"][key]["seconds"], axis=1) for key in STRATEGIES)
        gain = 1 - b / a
        cells[shape] = {"reference_median_s": float(np.median(a)), "compacted_median_s": float(np.median(b)),
                        "paired_median_reduction": float(np.median(gain)),
                        "paired95": np.quantile(np.median(gain[draws], axis=1), (.025, .975)).tolist(),
                        "count_state_bytes": {k: r["count_state_bytes"] for k, r in record["arms"].items()},
                        "max_probability_error": float(np.max(record["maximum_absolute_error"]))}
    primary = cells[manifest["primary_shape"]]
    passed = primary["paired_median_reduction"] >= manifest["primary_min_relative_speed"] and primary["paired95"][0] > 0
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": {f.stem: digest(f), p.stem: digest(p)},
                        "primary_gate": passed, "cpu": report["processor"], "results": cells})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("freeze", "run", "summary"))
    ap.add_argument("work", type=Path)
    ap.add_argument("output", type=Path, nargs="?")
    args = ap.parse_args()
    if args.phase == "freeze":
        freeze(args.work)
    elif args.phase == "run":
        run(args.work)
    else:
        summary(args.work, args.output)
