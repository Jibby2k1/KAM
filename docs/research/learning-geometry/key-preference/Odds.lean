import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace Odds
variable {ι : Type} (s : Finset ι) (p r d : ι → ℝ) (z : ℝ)
theorem centered (hp : ∑ i ∈ s, p i = 1) (hr : ∑ i ∈ s, r i = 1) :
    ∑ i ∈ s, (p i-r i) * (d i+z) = ∑ i ∈ s, (p i-r i) * d i := by
  simp_rw [mul_add]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib, hp, hr]
  ring
theorem jeffreys (hp : ∑ i ∈ s, p i = 1) (hr : ∑ i ∈ s, r i = 1)
    (h : ∀ i ∈ s, Real.log (p i) - Real.log (r i) = d i + z) :
    (∑ i ∈ s, p i * (Real.log (p i) - Real.log (r i))) +
    (∑ i ∈ s, r i * (Real.log (r i) - Real.log (p i))) =
    ∑ i ∈ s, (p i - r i) * d i := by
  rw [← centered s p r d z hp hr, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro i hi
  rw [← h i hi]
  ring
end Odds
#print axioms Odds.centered
#print axioms Odds.jeffreys
