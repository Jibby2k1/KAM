import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace Payoff
open Real
variable {ι : Type} (s : Finset ι) (r p y d : ι → ℝ) (z : ℝ)
noncomputable def kl (u v : ι → ℝ) :=
  ∑ i ∈ s, u i * (log (u i) - log (v i))
theorem gain (hy : ∑ i ∈ s, y i = 1) (hr : ∑ i ∈ s, r i = 1)
    (h : ∀ i ∈ s, log (p i) - log (r i) = d i - z) :
    (∑ i ∈ s, y i * (log (p i) - log (r i))) =
    (∑ i ∈ s, (y i - r i) * d i) - kl s r p := by
  have e : ∑ i ∈ s, (y i-r i)*z = 0 := by
    rw [← Finset.sum_mul,Finset.sum_sub_distrib,hy,hr,sub_self,zero_mul]
  unfold kl
  calc
    _ = ∑ i ∈ s, ((y i-r i)*d i - r i*(log (r i)-log (p i)) - (y i-r i)*z) := by
      refine Finset.sum_congr rfl ?_
      intro i hi
      rw [show log (p i) = d i - z + log (r i) from (sub_eq_iff_eq_add.mp (h i hi))]
      ring
    _ = _ := by rw [Finset.sum_sub_distrib,Finset.sum_sub_distrib,e,sub_zero]
theorem score (hy : ∑ i ∈ s, y i = 1) (hr : ∑ i ∈ s, r i = 1)
    (h : ∀ i ∈ s, log (p i) - log (r i) = d i - z) :
    (∑ i ∈ s, y i * (log (p i) - log (r i))) > 0 ↔
    (∑ i ∈ s, (y i - r i)*d i) > kl s r p := by
  rw [gain s r p y d z hy hr h]
  exact sub_pos
end Payoff
#print axioms Payoff.gain
#print axioms Payoff.score
