"""Compute mixture costs from the fixed adaptive Fisher timing receipt."""
from argparse import ArgumentParser
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean, median


def analyze(source):
    archive = source.read_bytes()
    report = json.loads(gzip.decompress(archive))
    groups = {}
    for width in (128, 256, 384):
        rows = [row for name, row in report["results"].items() if name.startswith(f"{width}-")]
        assert len(rows) == 8
        measured = {}
        for exact in ("dense_covariance_exact", "dense_factor_exact"):
            for clock in ("wall_samples_us", "process_cpu_samples_us"):
                cases = [(row["numerical"]["adaptive"]["decision"] != "exact_fallback",
                          median(row[clock]["adaptive_matrix_free"]), median(row[clock][exact])) for row in rows]
                accepted = [(adapt, ref) for resolved, adapt, ref in cases if resolved]
                fallen_back = [(adapt, ref) for resolved, adapt, ref in cases if not resolved]
                assert len(accepted) == 2 and len(fallen_back) == 6
                saving = mean(ref - adapt for adapt, ref in accepted)
                penalty = mean(adapt - ref for adapt, ref in fallen_back)
                assert saving > 0 and penalty > 0
                adaptive_cost = sum(adapt for _, adapt, _ in cases)
                exact_cost = sum(ref for _, _, ref in cases)
                measured[f"{exact}/{clock}"] = {
                    "accepted_mean_saving_us": saving,
                    "fallback_mean_extra_us": penalty,
                    "fractional_saving_in_equal_regime_mix": (exact_cost - adaptive_cost) / exact_cost,
                    "break_even_acceptance_at_observed_branch_costs": penalty / (saving + penalty),
                }
        groups[str(width)] = measured
    return {"protocol": "kam-adaptive-fisher-mixed-workload-timing-v1",
            "input_archive_sha256": sha256(archive).hexdigest(),
            "notes": "Descriptive sum of per-case median times with equal case weights. "
                     "The break-even calculation holds the observed accepted and fallback costs fixed.",
            "widths": groups}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = analyze(args.archive)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
