import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace ComplementaryMixture

variable {ι : Type*}

/-- A mixture preserves a shared per-outcome probability floor. -/
theorem blend_floor (p q r c a : ℝ) (ha : 0 ≤ a) (ha' : a ≤ 1)
    (hq : c*p ≤ q) (hr : c*p ≤ r) :
    c*p ≤ (1-a)*q+a*r := by
  calc
    c*p = (1-a)*(c*p)+a*(c*p) := by ring
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left hq (sub_nonneg.mpr ha'))
      (mul_le_mul_of_nonneg_left hr ha)

theorem log_gain_lower (x : ℝ) (h : -(1/2 : ℝ) ≤ x) :
    x-2*x^2 ≤ Real.log (1+x) := by
  have hp : 0 < 1+x := by linarith
  have loginv := Real.log_le_sub_one_of_pos (inv_pos.mpr hp)
  rw [Real.log_inv] at loginv
  have hstep : 1-(1+x)⁻¹ ≤ Real.log (1+x) := by linarith
  have denom : (1+x)⁻¹ ≤ 2 := by
    rw [← one_div, div_le_iff₀ hp]
    linarith
  have square : x^2*(1+x)⁻¹ ≤ x^2*2 :=
    mul_le_mul_of_nonneg_left denom (sq_nonneg x)
  calc
    x-2*x^2 ≤ x-x^2*(1+x)⁻¹ := by linarith
    _ = 1-(1+x)⁻¹ := by
      field_simp [hp.ne']
      ring
    _ ≤ _ := hstep

noncomputable def gain (s : Finset ι) (w ratio : ι → ℝ) (a : ℝ) :=
  ∑ i ∈ s, w i * Real.log (1+a*(ratio i-1))

/-- Any positively weighted gate requires positive mean excess
candidate-to-baseline probability on its group to reduce log loss. -/
theorem gain_upper (s : Finset ι) (w ratio : ι → ℝ) (a : ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hp : ∀ i ∈ s, 0 < 1+a*(ratio i-1)) :
    gain s w ratio a ≤ a*(∑ i ∈ s, w i*(ratio i-1)) := by
  unfold gain
  calc
    _ ≤ ∑ i ∈ s, w i*(a*(ratio i-1)) := by
      apply Finset.sum_le_sum
      intro i hi
      apply mul_le_mul_of_nonneg_left _ (hw i hi)
      simpa using Real.log_le_sub_one_of_pos (hp i hi)
    _ = _ := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i hi
      ring

/-- A lower bound quantifies the cost of variability in the ratio,
using the same fixed gate across a group. -/
theorem gain_lower (s : Finset ι) (w ratio : ι → ℝ) (a : ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (ha : 0 ≤ a) (hm : a ≤ 1/2)
    (hr : ∀ i ∈ s, 0 ≤ ratio i) :
    a*(∑ i ∈ s, w i*(ratio i-1)) - 2*a^2*(∑ i ∈ s, w i*(ratio i-1)^2) ≤
      gain s w ratio a := by
  unfold gain
  calc
    _ = ∑ i ∈ s, w i*(a*(ratio i-1)-2*(a*(ratio i-1))^2) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i hi
      ring
    _ ≤ _ := by
      apply Finset.sum_le_sum
      intro i hi
      apply mul_le_mul_of_nonneg_left _ (hw i hi)
      apply log_gain_lower
      have h := mul_nonneg ha (hr i hi)
      nlinarith

#print axioms blend_floor
#print axioms log_gain_lower
#print axioms gain_upper
#print axioms gain_lower

end ComplementaryMixture
