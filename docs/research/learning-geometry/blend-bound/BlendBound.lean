import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace BlendBound
noncomputable section

def mix (a h t : ℝ) := (1-a)*h + a*t

theorem single (a h t x : ℝ) (hm : 0 < mix a h t) (hx : 0 < x) :
    Real.log (mix a h t) - Real.log x ≤
      (1-a)*((h-x)/x) + a*((t-x)/x) := by
  have h₁ := Real.log_le_sub_one_of_pos (div_pos hm hx)
  rw [Real.log_div hm.ne' hx.ne'] at h₁
  refine h₁.trans_eq ?_
  unfold mix
  field_simp
  ring

theorem segment {ι : Type} (s : Finset ι) (a : ℝ) (ha : 0 ≤ a) (ha' : a ≤ 1)
    (h t x : ι → ℝ) (hm : ∀ i ∈ s, 0 < mix a (h i) (t i))
    (hx : ∀ i ∈ s, 0 < x i) :
    (∑ i ∈ s, (Real.log (mix a (h i) (t i)) - Real.log (x i))) ≤
    max (∑ i ∈ s, (h i - x i)/x i) (∑ i ∈ s, (t i - x i)/x i) := by
  have le := Finset.sum_le_sum (s := s) fun i hi =>
    single a (h i) (t i) (x i) (hm i hi) (hx i hi)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at le
  refine le.trans ?_
  generalize (∑ i ∈ s, (h i - x i)/x i) = H
  generalize (∑ i ∈ s, (t i - x i)/x i) = T
  nlinarith [mul_le_mul_of_nonneg_left (le_max_left H T) (sub_nonneg.mpr ha'),
    mul_le_mul_of_nonneg_left (le_max_right H T) ha]
end
end BlendBound
#print axioms BlendBound.single
#print axioms BlendBound.segment
