import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace KAM.BlockMassCertificate

/-- A mean-key proxy is exactly the scaled sum of logits in real arithmetic. -/
theorem mean_key_proxy {Key Axis : Type*} (keys : Finset Key) (axes : Finset Axis)
    (query : Axis → ℝ) (key : Key → Axis → ℝ) :
    (∑ j ∈ axes, query j * ((keys.card : ℝ)⁻¹ * ∑ i ∈ keys, key i j)) =
      (keys.card : ℝ)⁻¹ * ∑ i ∈ keys, ∑ j ∈ axes, query j * key i j := by
  conv_rhs => rw [Finset.sum_comm, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  conv_rhs => rw [← Finset.mul_sum]
  ring

noncomputable def exponentialMass {Key : Type*} (keys : Finset Key) (logit : Key → ℝ) : ℝ :=
  ∑ i ∈ keys, Real.exp (logit i)

/-- A certified logit envelope gives an exact bound for a finite group's softmax numerator. -/
theorem bounded_group_mass {Key : Type*} (keys : Finset Key) (logit : Key → ℝ) (low high : ℝ)
    (bounds : ∀ i ∈ keys, low ≤ logit i ∧ logit i ≤ high) :
    keys.card * Real.exp low ≤ exponentialMass keys logit ∧
    exponentialMass keys logit ≤ keys.card * Real.exp high := by
  unfold exponentialMass
  constructor
  · calc
      _ = ∑ _i ∈ keys, Real.exp low := by simp [Finset.sum_const, nsmul_eq_mul]
      _ ≤ _ := Finset.sum_le_sum (fun i hi => Real.exp_le_exp.mpr (bounds i hi).1)
  · calc
      _ ≤ ∑ _i ∈ keys, Real.exp high := Finset.sum_le_sum (fun i hi => Real.exp_le_exp.mpr (bounds i hi).2)
      _ = _ := by simp [Finset.sum_const, nsmul_eq_mul]

/-- A lower retained-mass bound and an upper omitted-mass bound certify the retained fraction. -/
theorem retained_fraction_lower (retained omitted lower upper : ℝ)
    (nonneg_lower : 0 ≤ lower) (nonneg_omitted : 0 ≤ omitted)
    (retained_bound : lower ≤ retained) (omitted_bound : omitted ≤ upper)
    (positive_bounds : 0 < lower + upper) (positive_total : 0 < retained + omitted) :
    lower / (lower + upper) ≤ retained / (retained + omitted) := by
  have cross : lower * omitted ≤ retained * upper := calc
    _ ≤ retained * omitted := mul_le_mul_of_nonneg_right retained_bound nonneg_omitted
    _ ≤ _ := mul_le_mul_of_nonneg_left omitted_bound (nonneg_lower.trans retained_bound)
  apply (div_le_div_iff₀ positive_bounds positive_total).mpr
  nlinarith

/-- The division-free check is sufficient for a target fraction between zero and one. -/
theorem target_mass_certified (retained omitted lower upper target : ℝ)
    (target_nonneg : 0 ≤ target) (target_le_one : target ≤ 1)
    (retained_bound : lower ≤ retained) (omitted_bound : omitted ≤ upper)
    (positive_total : 0 < retained + omitted)
    (test : target * upper ≤ (1 - target) * lower) :
    target ≤ retained / (retained + omitted) := by
  have cross : target * omitted ≤ (1 - target) * retained := calc
    _ ≤ target * upper := mul_le_mul_of_nonneg_left omitted_bound target_nonneg
    _ ≤ (1 - target) * lower := test
    _ ≤ _ := mul_le_mul_of_nonneg_left retained_bound (by linarith)
  apply (le_div_iff₀ positive_total).mpr
  nlinarith

end KAM.BlockMassCertificate
