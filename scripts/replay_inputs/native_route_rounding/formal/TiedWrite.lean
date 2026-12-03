import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.Abel

namespace KAM.HardRouteJump

variable {I V : Type*} [DecidableEq I]
variable [AddCommGroup V] [Module ℝ V]

noncomputable def supportMass (group : Finset I) (weight : I → ℝ) : ℝ :=
  ∑ i ∈ group, weight i

noncomputable def normalizedWrite (group : Finset I) (weight : I → ℝ) (value : I → V) : V :=
  (supportMass group weight)⁻¹ • (∑ i ∈ group, weight i • value i)

noncomputable def tiedFraction (common : Finset I) (weight : I → ℝ) (i : I) : ℝ :=
  weight i/(supportMass common weight + weight i)

/-- Swapping a tied weight leaves the denominator and every common numerator contribution fixed. -/
theorem tied_swap_write_jump (common : Finset I) (w : I → ℝ) (v : I → V) (i j : I)
    (hi : i ∉ common) (hj : j ∉ common) (tied : w i = w j) :
    normalizedWrite (insert i common) w v - normalizedWrite (insert j common) w v =
      tiedFraction common w i • (v i - v j) := by
  simp only [normalizedWrite, tiedFraction, supportMass, Finset.sum_insert hi, Finset.sum_insert hj, ← tied]
  rw [← smul_sub]
  have diff :
      (w i • v i + ∑ k ∈ common, w k • v k) -
        (w i • v j + ∑ k ∈ common, w k • v k) = w i • (v i - v j) := by
    rw [smul_sub]
    abel
  rw [diff, smul_smul, add_comm (w i), mul_comm _ (w i), div_eq_mul_inv]

omit [DecidableEq I] in
theorem tied_fraction_positive (common : Finset I) (w : I → ℝ) (i : I)
    (coin : 0 < w i) (commonNonnegative : ∀ k ∈ common, 0 ≤ w k) :
    0 < tiedFraction common w i := by
  exact div_pos coin (add_pos_of_nonneg_of_pos (Finset.sum_nonneg commonNonnegative) coin)

/-- A fixed outer gate scales the route jump; a common additive residual cancels. -/
theorem tied_swap_fixed_gate_jump (common : Finset I) (w : I → ℝ) (v : I → V) (i j : I)
    (hi : i ∉ common) (hj : j ∉ common) (tied : w i = w j) (gate : ℝ) (offset : V) :
    (offset + gate • normalizedWrite (insert i common) w v) -
      (offset + gate • normalizedWrite (insert j common) w v) =
      (gate * tiedFraction common w i) • (v i - v j) := by
  rw [show (offset + gate • normalizedWrite (insert i common) w v) -
      (offset + gate • normalizedWrite (insert j common) w v) =
      gate • (normalizedWrite (insert i common) w v - normalizedWrite (insert j common) w v) by
      rw [smul_sub]; abel,
    tied_swap_write_jump common w v i j hi hj tied, smul_smul]

noncomputable def exponentWeights (score : I → ℝ) (temperature : ℝ) : I → ℝ :=
  fun i => Real.exp (score i/temperature)

noncomputable def routeSoftmax (group : Finset I) (score : I → ℝ) (temperature : ℝ) (v : I → V) : V :=
  normalizedWrite group (exponentWeights score temperature) v

theorem tied_score_softmax_route_jump (common : Finset I) (score : I → ℝ) (temperature : ℝ)
    (v : I → V) (i j : I) (hi : i ∉ common) (hj : j ∉ common) (tieScore : score i = score j) :
    routeSoftmax (insert i common) score temperature v - routeSoftmax (insert j common) score temperature v =
      tiedFraction common (exponentWeights score temperature) i • (v i - v j) :=
  tied_swap_write_jump common _ v i j hi hj (by simp only [exponentWeights, tieScore])

end KAM.HardRouteJump

namespace KAM.HardRouteJump

variable {I V : Type*} [DecidableEq I]
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

theorem tied_swap_norm (common : Finset I) (w : I → ℝ) (v : I → V) (i j : I)
    (hi : i ∉ common) (hj : j ∉ common) (tied : w i = w j)
    (coin : 0 < w i) (commonNonnegative : ∀ k ∈ common, 0 ≤ w k) :
    ‖normalizedWrite (insert i common) w v - normalizedWrite (insert j common) w v‖ =
      tiedFraction common w i * ‖v i - v j‖ := by
  rw [tied_swap_write_jump common w v i j hi hj tied, norm_smul,
    Real.norm_of_nonneg (tied_fraction_positive common w i coin commonNonnegative).le]

theorem tied_score_route_jump_nonzero_iff (common : Finset I) (score : I → ℝ) (temperature : ℝ)
    (v : I → V) (i j : I) (hi : i ∉ common) (hj : j ∉ common) (tieScore : score i = score j) :
    routeSoftmax (insert i common) score temperature v ≠ routeSoftmax (insert j common) score temperature v ↔
      v i ≠ v j := by
  let w := exponentWeights score temperature
  have tie : w i = w j := by simp only [w, exponentWeights, tieScore]
  have pos (k : I) : 0 < w k := Real.exp_pos _
  have h := tied_swap_norm common w v i j hi hj tie (pos i) (fun k _ => (pos k).le)
  have weight := tied_fraction_positive common w i (pos i) (fun k _ => (pos k).le)
  change normalizedWrite (insert i common) w v ≠ normalizedWrite (insert j common) w v ↔ v i ≠ v j
  calc
    _ ↔ 0 < ‖normalizedWrite (insert i common) w v - normalizedWrite (insert j common) w v‖ := by
      rw [norm_pos_iff, sub_ne_zero]
    _ ↔ 0 < ‖v i - v j‖ := by
      rw [h, mul_pos_iff_of_pos_left weight]
    _ ↔ _ := by rw [norm_pos_iff, sub_ne_zero]

end KAM.HardRouteJump
