import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

open scoped BigOperators InnerProductSpace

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

/-- The query and key reconstruction residuals bound the exact dot-product error. -/
theorem reconstructed_dot_error {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (query key approxQuery approxKey : E) :
    |⟪query, key⟫_ℝ - ⟪approxQuery, approxKey⟫_ℝ| ≤
      ‖query - approxQuery‖ * ‖key‖ + ‖approxQuery‖ * ‖key - approxKey‖ := by
  have split :
      ⟪query, key⟫_ℝ - ⟪approxQuery, approxKey⟫_ℝ =
        ⟪query - approxQuery, key⟫_ℝ + ⟪approxQuery, key - approxKey⟫_ℝ := by
    simp only [inner_sub_left, inner_sub_right]
    ring
  rw [split]
  exact (abs_add_le _ _).trans
    (add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _))

/-- Either expansion is valid, so their minimum is also an error bound. -/
theorem reconstructed_dot_error_min {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (query key approxQuery approxKey : E) :
    |⟪query, key⟫_ℝ - ⟪approxQuery, approxKey⟫_ℝ| ≤
      min (‖query - approxQuery‖ * ‖key‖ + ‖approxQuery‖ * ‖key - approxKey‖)
        (‖query - approxQuery‖ * ‖approxKey‖ + ‖query‖ * ‖key - approxKey‖) := by
  apply le_min (reconstructed_dot_error query key approxQuery approxKey)
  have swapped := reconstructed_dot_error key query approxKey approxQuery
  rw [real_inner_comm query key, real_inner_comm approxQuery approxKey,
    mul_comm ‖key - approxKey‖ ‖query‖, mul_comm ‖approxKey‖ ‖query - approxQuery‖,
    add_comm] at swapped
  exact swapped

/-- Scored coordinate groups can be removed from the remaining error budget. -/
theorem partial_group_dot_error {Group E : Type*} [DecidableEq Group]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] (groups scored : Finset Group)
    (query key : Group → E) (valid : scored ⊆ groups) :
    |(∑ g ∈ groups, ⟪query g, key g⟫_ℝ) - ∑ g ∈ scored, ⟪query g, key g⟫_ℝ| ≤
      ∑ g ∈ groups \ scored, ‖query g‖ * ‖key g‖ := by
  classical
  rw [← Finset.sum_sdiff valid]
  ring_nf
  exact (Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun g _ => abs_real_inner_le_norm (query g) (key g))

/-- Each key may have a separate logit estimate and a separate outward error bound. -/
theorem estimated_group_mass {Key : Type*} (keys : Finset Key) (logit approx error : Key → ℝ)
    (sound : ∀ i ∈ keys, |logit i - approx i| ≤ error i) :
    (∑ i ∈ keys, Real.exp (approx i - error i)) ≤ exponentialMass keys logit ∧
      exponentialMass keys logit ≤ ∑ i ∈ keys, Real.exp (approx i + error i) := by
  unfold exponentialMass
  constructor <;> apply Finset.sum_le_sum <;> intro i mem
  · apply Real.exp_le_exp.mpr
    have left := (abs_le.mp (sound i mem)).1
    linarith
  · apply Real.exp_le_exp.mpr
    have right := (abs_le.mp (sound i mem)).2
    linarith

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

/-- The reverse mass bounds can safely send a row to dense fallback. -/
theorem target_mass_impossible (retained omitted upper lower target : ℝ)
    (target_nonneg : 0 ≤ target) (target_le_one : target ≤ 1)
    (retained_bound : retained ≤ upper) (omitted_bound : lower ≤ omitted)
    (positive_total : 0 < retained + omitted)
    (test : (1 - target) * upper < target * lower) :
    retained / (retained + omitted) < target := by
  have cross : (1 - target) * retained < target * omitted := calc
    _ ≤ (1 - target) * upper := mul_le_mul_of_nonneg_left retained_bound (by linarith)
    _ < target * lower := test
    _ ≤ target * omitted := mul_le_mul_of_nonneg_left omitted_bound target_nonneg
  apply (div_lt_iff₀ positive_total).mpr
  nlinarith

end KAM.BlockMassCertificate
