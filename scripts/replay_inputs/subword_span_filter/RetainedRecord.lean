import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace RetainedRecord

abbrev mix (g b c : ℝ) : ℝ := (1-g)*b+g*c

/-- The denominator is the fixed one-token probability. The numerator is
    the part of that probability attributable to the cache branch. -/
theorem cache_posterior_bounds (g b c : ℝ) (hg : 0 ≤ g) (hg' : g ≤ 1)
    (hb : 0 ≤ b) (hc : 0 ≤ c) (positive : 0 < mix g b c) :
    0 ≤ g*c/mix g b c ∧ g*c/mix g b c ≤ 1 := by
  refine ⟨div_nonneg (mul_nonneg hg hc) positive.le, (div_le_one positive).2 ?_⟩
  exact le_add_of_nonneg_left (mul_nonneg (sub_nonneg.mpr hg') hb)

/-- An unsupported first token leaves the next one-token prediction unchanged. -/
theorem no_first_support (g b α nextBase branch : ℝ) :
    mix (α*(g*0/mix g b 0)) nextBase branch = nextBase := by simp [mix]

/-- Conditioned record probabilities sum to one whenever a match has positive mass. -/
theorem posterior_normalized {I : Type*} (s : Finset I) (mass : I → ℝ)
    (positive : 0 < ∑ i ∈ s, mass i) :
    (∑ i ∈ s, mass i / (∑ j ∈ s, mass j)) = 1 := by
  rw [← Finset.sum_div, div_self positive.ne']

/-- First-token mass times its conditional successor mass recovers the joint. -/
theorem factor_joint (first joint : ℝ) (positive : first ≠ 0) :
    first*(joint/first)=joint := by
  field_simp [positive]

/-- Product coupling of normalized marginals preserves the first margin. -/
theorem product_first_margin {V : Type*} (s : Finset V) (p : V → ℝ)
    (total : ∑ x ∈ s, p x = 1) (a : ℝ) :
    (∑ x ∈ s, a*p x) = a := by
  rw [← Finset.mul_sum, total, mul_one]

/-- Product coupling likewise preserves the successor margin. -/
theorem product_second_margin {V : Type*} (s : Finset V) (p : V → ℝ)
    (total : ∑ x ∈ s, p x = 1) (b : ℝ) :
    (∑ x ∈ s, p x*b) = b := by
  rw [← Finset.sum_mul, total, one_mul]

/-- Dividing a record's weight between otherwise identical copies preserves its emissions. -/
theorem clone_mass (fraction w first second : ℝ) :
    (fraction*w)*first*second+((1-fraction)*w)*first*second=w*first*second := by
  ring

/-- Conditioning helps the successor exactly when the two emissions
    have positive covariance under the record distribution. -/
theorem conditional_gain_sign (first joint second : ℝ) (pos : 0 < first) :
    second < joint/first ↔ first*second < joint := by
  rw [lt_div_iff₀ pos, mul_comm second first]

end RetainedRecord

#print axioms RetainedRecord.cache_posterior_bounds
#print axioms RetainedRecord.no_first_support
#print axioms RetainedRecord.posterior_normalized
#print axioms RetainedRecord.factor_joint
#print axioms RetainedRecord.product_first_margin
#print axioms RetainedRecord.product_second_margin
#print axioms RetainedRecord.clone_mass
#print axioms RetainedRecord.conditional_gain_sign
