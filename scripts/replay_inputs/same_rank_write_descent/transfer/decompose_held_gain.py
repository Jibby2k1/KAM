"""Measure alignment and edit energy on the already sealed generated comparison."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

import run_generated as baseline

FIT_PIN = "8559ab794327d6d7fec6b971543d85877671ef2d7348e0bdce8597357869cd0f"
RESULT_PIN = "dcd4b797cb1a42a2630d36f22d54e9943e0c5ffb32cfac53e760bf8a21075fd3"


def measure(seed, values):
    stock, _, marginal, signal = baseline.axes(seed)
    reads, residual = baseline.families(seed, 3, baseline.HELD_FAMILIES, marginal, signal)
    correction = torch.from_numpy(values["effective"]) - stock
    identity, _ = baseline.grade_one(seed, values)
    results = []
    for i, coordinates in enumerate((reads, reads @ baseline.ROTATE.T)):
        displacement = torch.einsum("npr,atdr->natpd", coordinates, correction)
        alignment = (residual[:, None, None] * displacement).sum(dim=-1).mean(dim=-1)
        energy = displacement.square().sum(dim=-1).mean(dim=-1) / 2.
        delta = identity[:, i, :, :1] - identity[:, i]
        baseline.check(np.allclose((alignment - energy).numpy(), delta, rtol=0, atol=1e-13),
                       "exact held loss benefit failed its alignment and energy decomposition")
        results.append(torch.stack((alignment, energy), dim=-1).numpy())
    return np.stack(results, axis=1)


def summarize(pairs):
    by_fit = pairs.mean(axis=1)
    result = by_fit.mean(axis=0)
    report = {}
    for i, view in enumerate(baseline.VIEWS):
        report[view] = {}
        for j, arm in enumerate(baseline.ARMS):
            report[view][arm] = []
            for k, age in enumerate(baseline.AGES):
                dot, energy = map(float, result[i, j, k])
                report[view][arm].append({"age": age, "alignment": dot, "edit_energy_cost": energy,
                                          "net_held_benefit": dot - energy})
    return report, float(np.abs(by_fit[:, 1, 2, :, 0]).max())


def main():
    torch.set_num_threads(1)
    ap = ArgumentParser(description=__doc__)
    for name in ("fit-dir", "exact-grade", "output"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    args = ap.parse_args()
    sealed = args.exact_grade.read_bytes()
    baseline.check(baseline.digest(sealed) == RESULT_PIN, "the exact original held grade is required")
    qualified = json.loads(sealed)
    _, fits = baseline.load_fit(args.fit_dir, FIT_PIN)
    table, max_rotated_alignment = summarize(np.stack([measure(seed, fits[seed]) for seed in baseline.SEEDS]))
    original = qualified["analysis"]["age_held"]
    for view, items in table.items():
        for arm, rows in items.items():
            for row, registered in zip(rows, original[view][arm], strict=True):
                baseline.check(abs(row["net_held_benefit"] - registered["mean_benefit"]) < 1e-13,
                               "decomposition did not reproduce the published held mean")
    value = {"study": "kam-generated-rank-two-held-error-decomposition-v1", "phase": "posthoc_exact_generated",
             "fit_pin": FIT_PIN, "original_grade_pin": RESULT_PIN, "views": table,
             "max_absolute_rotated_paired_alignment_across_fits_and_ages": max_rotated_alignment,
             "real_source_opened": False, "additional_fit_executed": False}
    flag = baseline.write(args.output, baseline.canonical(value))
    print(flag, args.output.name)


if __name__ == "__main__":
    main()
