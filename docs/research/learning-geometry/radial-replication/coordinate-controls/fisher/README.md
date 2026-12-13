# Output sensitivity measures relative motion

**Changing every logit by the same amount is invisible. Moving the logits apart is visible, but reversing all those changes gives exactly the same sensitivity.** The signed change for the observed target can reverse.

## Finite statement

Take a fixed finite law p with nonnegative entries summing to one, a vector v of real directional logit derivatives and μ = Σᵢ pᵢ vᵢ. Lean checks

    F(v) = Σᵢ pᵢ (vᵢ − μ)²
         = Σᵢ pᵢ vᵢ² − μ²
         = ½ Σᵢ Σⱼ pᵢ pⱼ (vᵢ − vⱼ)².

Each ordered pair occurs in the double sum. F is nonnegative, and vanishes exactly when v is constant over the positive-probability support. Values at zero-weight entries can be arbitrary. For constants a and b, F(av + b) = a² F(v). This proves shift invariance and reversal.

Define the target score sᵧ = μ − vᵧ. The model-weighted mean of sᵧ² is F. Reversal negates each sᵧ. For a target of weight pᵧ < 1, Lean also proves

    pᵧ sᵧ² ≤ (1 − pᵧ) F.

For positive pᵧ this allows a larger absolute score on a rarer target at the same sensitivity. The bound is tight for a two-outcome law. For example, equal probabilities and v = (1,−1) give F = 1 and s₀ = −1. Reversing v gives s₀ = +1 at the same F. A curvature-only decision cannot separate them.

## Scope

With logits along a differentiable path and p the softmax at zero, differentiating the observed negative log probability gives sᵧ. Under twice differentiable logits, the second derivative of KL from the initial distribution to the perturbed one at zero is F. The [companion derivation and numerical fixture](../calculus.md) supply this calculus interpretation. Lean verifies the finite identities given p and v. It does not verify softmax differentiation, any network implementation, a finite intervention or an empirical benefit. The expectations use the model law for one context, which can differ from observed target frequencies.

[Proof](Fisher.lean) · [Audit](audit.log). Run `lake env lean -DwarningAsError=true Fisher.lean` with Mathlib v4.23.0. Lean 4.23.0 verified ten theorems with warnings as errors. Only propext, Classical.choice and Quot.sound appear. No model or cluster job was run.
