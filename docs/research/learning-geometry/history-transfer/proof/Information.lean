import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring

namespace Information
open Real
variable {ι : Type} (s : Finset ι) (p q r z : ι → ℝ)
noncomputable def kl (u v : ι → ℝ) :=
  ∑ i ∈ s, u i * (log (u i) - log (v i))
-- For probabilities, p is history, q the projected distribution and r a comparison.
-- Log ratios in a single temperature family are affine in the baseline logits.
theorem remainder (hp : ∑ i ∈ s, p i = 1) (hq : ∑ i ∈ s, q i = 1)
    (a b : ℝ) (h : ∀ i ∈ s, log (q i) - log (r i) = a * z i + b) :
    kl s p r = kl s p q + kl s q r +
      a * ((∑ i ∈ s, p i * z i) - ∑ i ∈ s, q i * z i) := by
  have step : kl s p r = kl s p q + a * (∑ i ∈ s, p i * z i) + b * (∑ i ∈ s, p i) := by
    unfold kl
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [show log (r i) = log (q i) - (a * z i + b) by rw [← h i hi]; ring]
    ring
  have sub : kl s q r = a * (∑ i ∈ s, q i * z i) + b * (∑ i ∈ s, q i) := by
    unfold kl
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [h i hi]
    ring
  rw [step, sub, hp, hq]
  ring

theorem matched (hp : ∑ i ∈ s, p i = 1) (hq : ∑ i ∈ s, q i = 1)
    (a b : ℝ) (h : ∀ i ∈ s, log (q i) - log (r i) = a * z i + b)
    (e : (∑ i ∈ s, p i * z i) = ∑ i ∈ s, q i * z i) :
    kl s p r = kl s p q + kl s q r := by
  rw [remainder s p q r z hp hq a b h, e, sub_self, mul_zero, add_zero]
#print axioms remainder
#print axioms matched
end Information
