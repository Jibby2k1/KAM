import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Interaction
open Real
variable {ι : Type} (s : Finset ι) (x y b r : ι → ℝ)
noncomputable def factor := ∑ i ∈ s, b i * r i / x i
noncomputable def effect (i : ι) := -log (x i) - log (y i) + log (b i) + log (r i)
theorem normalizer (z : ℝ) (hy : ∑ i ∈ s, y i = 1)
    (h : ∀ i ∈ s, y i*z = b i*r i/x i) : z = factor s x b r := by
  unfold factor
  calc
    z = (∑ i ∈ s, y i)*z := by rw [hy,one_mul]
    _ = _ := by rw [Finset.sum_mul];exact Finset.sum_congr rfl h
theorem invariant (z : ℝ) (hz : 0 < z) (i : ι)
    (hx : 0 < x i) (hy : 0 < y i) (hb : 0 < b i) (hr : 0 < r i)
    (h : y i*z = b i*r i/x i) : effect x y b r i = log z := by
  have q := congrArg Real.log h
  rw [log_mul hy.ne' hz.ne',log_div (mul_pos hb hr).ne' hx.ne',log_mul hb.ne' hr.ne'] at q
  unfold effect
  linarith
theorem covariance (hx : ∀ i ∈ s, 0 < x i) (mx : ∑ i ∈ s, x i = 1)
    (mb : ∑ i ∈ s, b i = 1) (mr : ∑ i ∈ s, r i = 1) :
    (∑ i ∈ s, (b i - x i)*(r i - x i)/x i) = factor s x b r - 1 := by
  calc
    _ = ∑ i ∈ s, (b i*r i/x i - b i - r i + x i) := by
      refine Finset.sum_congr rfl ?_
      intro i hi
      have hn := (hx i hi).ne'
      field_simp
      ring
    _ = _ := by
      unfold factor
      rw [Finset.sum_add_distrib,Finset.sum_sub_distrib,Finset.sum_sub_distrib,mx,mb,mr]
      ring
end Interaction
#print axioms Interaction.normalizer
#print axioms Interaction.invariant
#print axioms Interaction.covariance
