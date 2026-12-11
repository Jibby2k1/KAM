import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

namespace ClassMass

/-- A normalized, reweighted class keeps its original probability mass. -/
theorem normalize_class (mass subtotal : ℝ) (h : subtotal ≠ 0) :
    mass / subtotal * subtotal = mass := by
  field_simp [h]

/-- The target's subset of one class cannot receive more than the
total class mass. The simplex permits equality by putting the mass
on any one target occurrence. -/
theorem oracle_upper [DecidableEq ι] (group correct : Finset ι) (p : ι → ℝ)
    (inc : correct ⊆ group) (positive : ∀ i ∈ group, 0 ≤ p i) :
    (∑ i ∈ correct, p i) ≤ ∑ i ∈ group, p i := by
  exact Finset.sum_le_sum_of_subset_of_nonneg inc fun i hi _ => positive i hi

/-- Moving mass between two positions that emit the same token
leaves the token's total probability invariant. -/
theorem identical_token_swap (left right added : ℝ) :
    (left + added) + (right - added) = left + right := by ring

/-- A bounded interpolation cannot move the token's probability
outside the interval between its baseline and the sharp ceiling. -/
theorem partial_tilt_bound (base upper dose : ℝ)
    (h : base ≤ upper) (hd : 0 ≤ dose) (hle : dose ≤ 1) :
    base ≤ base + dose*(upper-base) ∧ base + dose*(upper-base) ≤ upper := by
  constructor
  · nlinarith [mul_nonneg hd (sub_nonneg.mpr h)]
  · nlinarith [mul_nonneg (sub_nonneg.mpr hle) (sub_nonneg.mpr h)]

/-- Under a factor-two relative tilt, target mass is maximized
when its positions take the upper weight and others the lower. -/
theorem bounded_target_share (p a b : ℝ)
    (hp : 0 ≤ p) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (a_hi : a ≤ 2*p) (b_lo : 1-p ≤ b) (mass : 0 < a+b) :
    a/(a+b) ≤ (2*p)/(1+p) := by
  have h : 0 < 1+p := by linarith
  apply (div_le_div_iff₀ mass h).2
  have hstep₁ := mul_le_mul_of_nonneg_left b_lo (show 0 ≤ 2*p by positivity)
  by_cases hpos : p ≤ 1
  · have hstep₂ := mul_le_mul_of_nonneg_right a_hi (sub_nonneg.mpr hpos)
    nlinarith
  · have hstep₂ := mul_nonpos_of_nonneg_of_nonpos ha (sub_nonpos.mpr (le_of_lt (lt_of_not_ge hpos)))
    have hstep₃ : 0 ≤ (2*p)*b := mul_nonneg (by positivity) hb
    nlinarith

end ClassMass

#print axioms ClassMass.normalize_class
#print axioms ClassMass.oracle_upper
#print axioms ClassMass.identical_token_swap
#print axioms ClassMass.partial_tilt_bound

#print axioms ClassMass.bounded_target_share
