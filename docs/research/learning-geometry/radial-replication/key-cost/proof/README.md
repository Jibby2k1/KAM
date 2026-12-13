# Why an attention row can be matched at equal forward KL

Fix one head and one query. Keep only its visible keys. Let p be the strictly positive attention distribution over those keys before the local edit. Add s times the score edit d to the logits, giving a new distribution q(s). Choosing s ≥ 0 preserves the direction of the edit.

**For a nonconstant edit, every finite nonnegative forward KL budget has exactly one nonnegative scale.** A constant edit costs zero at any scale. This includes the first causal row with one visible key. A permutation within the visible row preserves nonconstancy, but later layers may have different input states. The condition must hold for the edit actually evaluated in each row.

## Derivation

Let μ be the average edit under p and xᵢ = dᵢ − μ. Writing qᵢ(s) = pᵢ exp(s dᵢ) / Σⱼ pⱼ exp(s dⱼ) gives

**K(s) = KL(p ‖ q(s)) = log Σᵢ pᵢ exp(s xᵢ).**

This also equals logsumexp(u + s d) − logsumexp(u) − s μ for original logits u. The proof continues the finite tilt and KL identities from the earlier retrieval studies.

For 0 ≤ s < t and any nonzero x, the increase exp(t x) − exp(s x) strictly exceeds (t − s)x. This follows from the exponential tangent inequality and the fact that x and exp(s x) − 1 have the same weak sign. Averaging cancels the linear term because the centered edit has zero mean. At least one strictly positive term remains. Taking the logarithm therefore gives K(t) > K(s).

K starts at zero and is continuous. A nonconstant edit has at least one centered entry xᵢ > 0. Its single contribution gives K(s) ≥ log pᵢ + s xᵢ, which grows without bound. Existence follows from the intermediate value theorem, and strict increase gives uniqueness.

## Numerical scope

Let M be the largest centered edit. The proved increment bound gives K(t) − K(s) ≤ M(t − s) for ordered scales. In exact arithmetic, after 36 bisections of a valid bracket [0,H], the midpoint's cost error is at most M H / 2³⁷. This is a consequence of the bound and ordinary interval halving. A nearly constant edit can require a large H.

The implementation allows 24 doublings from one, then 36 bisections. It treats targets at or below 10⁻¹² as zero. These are numerical choices. Floating-point rounding can affect bracketing and the final score addition. The implementation checks the resulting per-row cost against tolerance 10⁻⁵ times (1 + target). Lean proves the real-arithmetic statements. It gives no guarantee that a fixed iteration count, machine precision or rounded softmax kernel will meet that tolerance.

Equal local forward KL constrains one scalar per row. It leaves value-vector changes, downstream trajectories and prediction quality unconstrained.

[Lean source](Ray.lean) · [Compiler and axiom audit](audit.log)

Lean 4.23.0 with Mathlib v4.23.0 checks all 16 results with warnings treated as errors. Run `lake env lean -DwarningAsError=true Ray.lean` inside a compatible Mathlib project. Axiom reports contain only propext, Classical.choice and Quot.sound.
