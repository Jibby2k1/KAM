# Same model, new metric, opposite ranking

**Both probes can become more sensitive relative to the reference, yet trade places.** This can happen under one shared metric change, with the Fisher matrix and both probes held fixed. No training is required.

![Exact example of the two ratios crossing at one third](crossover.svg)

## What changed?

Suppose raw displacement δ is written as Ax in a new coordinate system. The raw Fisher matrix G becomes AᵀGA, and the probe covector w becomes Aᵀw. For the same physical displacement, the quadratic sensitivity and probe change agree exactly in both coordinates.

A different operation is to choose a unit vector along the transformed covector. Mapping that choice back to physical coordinates produces

    δ(M) = Mw / √(wᵀMw),    M = AAᵀ.

The direction and physical length can both change. The average reference sensitivity for isotropic unit directions in the new coordinates is tr(GM)/d. In this notation M acts on covectors. The corresponding norm for physical displacements uses M⁻¹. For invertible A, a pure re-expression of the same physical intervention and reference distribution leaves their ratio unchanged.

## A verified reversal

Take G = [[1,1],[1,2]], C = diag(2/5,8/5), and probes (3,2) and (0,1). Lean verifies both matrices are positive definite. Probe rescaling cancels in the ratio.

| Shared geometry | Probe (3,2) | Probe (0,1) |
|---|---:|---:|
| Identity | 58/39 ≈ 1.487 | 4/3 ≈ 1.333 |
| C | 74/45 ≈ 1.644 | 16/9 ≈ 1.778 |

Along M(t) = (1−t)I + tC, let x = 1−3t/5 and y = 1+3t/5. The first ratio minus the second is 6x(1−3t) / [(9x+4y)(x+2y)]. Both diagonal entries stay positive, so the ordering changes exactly once at t = 1/3. For the first probe the physical direction changes from (3,2) to a multiple of (3,8). The second stays vertical but changes length. Since both probes share the same reference here, a change of reference alone cannot explain the reversal.

## Connection to the scale study

For unit raw w, put m = (Mw)ᵀG(Mw), n = wᵀMw, L = ‖Mw‖², f = wᵀGw, T = tr(G), U = tr(GM). With positive denominators and f > 0, the [diagnostic ratio](../SCALE.md) splits exactly as

    R(M) = dm / (nU)
    R(M) / R(I) = [(m/L)/f] × [L/n] × [T/U].

The three factors compare sensitivity along the new unit physical direction, squared physical length, and inverse reference sensitivity. Uniformly rescaling M by a positive constant cancels from the product. Trace normalization therefore fixes an otherwise arbitrary scale when comparing the individual factors.

[Lean](Metric.lean) verifies the dimension-independent scalar factorization and scale cancellation. The change-of-coordinate identities, probe rescaling, explicit reversal and entire crossover proof are two-dimensional. [Audit](audit.log) checked nine results in Lean 4.23.0 with warnings as errors, using only propext, Classical.choice and Quot.sound. The analytic example does not identify what caused a particular learned model's ordering. No model outcomes were computed. Use `lake env lean -DwarningAsError=true Metric.lean` with Mathlib v4.23.0 and `python3 -B figure.py` to reproduce.
