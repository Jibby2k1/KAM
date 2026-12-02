import GaussianRidgeUpdate
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.Analysis.SpecialFunctions.Log.Basic

open Matrix
open scoped Matrix
open KAM.GaussianRidgeUpdate

namespace KAM.BridgeInformation

variable {n : Type*} [Fintype n] [DecidableEq n]

noncomputable def crossLeverage (A : Matrix n n ℝ) (z x : n → ℝ) : ℝ :=
  z ⬝ᵥ (A⁻¹ *ᵥ x)

noncomputable def targetReduction (A : Matrix n n ℝ) (z x : n → ℝ) (weight : ℝ) : ℝ :=
  leverage A z - leverage (updatedPrecision A x weight) z

noncomputable def logGain (A : Matrix n n ℝ) (x : n → ℝ) (weight : ℝ) : ℝ :=
  Real.log (updatedPrecision A x weight).det - Real.log A.det

omit [DecidableEq n] in
/-- Adding a nonnegatively weighted row preserves the positive precision assumption. -/
theorem insertion_posDef {A : Matrix n n ℝ} (hA : A.PosDef)
    (x : n → ℝ) {weight : ℝ} (hw : 0 ≤ weight) :
    (updatedPrecision A x weight).PosDef := by
  let row : Matrix Unit n ℝ := fun _ i => x i
  have outer_eq : rowᴴ * row = vecMulVec x x := by
    ext i j
    simp [Matrix.mul_apply, row, vecMulVec_apply]
  have outer_pos : (vecMulVec x x).PosSemidef :=
    outer_eq ▸ Matrix.posSemidef_conjTranspose_mul_self row
  exact hA.add_posSemidef (outer_pos.smul hw)

/-- The published inverse identity gives the one-row reduction for a specific held direction. -/
theorem target_reduction_eq {A : Matrix n n ℝ} (hA : A.PosDef)
    (z x : n → ℝ) {weight : ℝ} (hw : 0 ≤ weight) :
    targetReduction A z x weight = (weight / denominator A x weight) * (crossLeverage A z x)^2 := by
  unfold targetReduction crossLeverage
  rw [predictive_leverage_update hA z x weight (nonnegative_weight_denominator_pos hA x hw)]
  ring

theorem target_reduction_nonneg {A : Matrix n n ℝ} (hA : A.PosDef)
    (z x : n → ℝ) {weight : ℝ} (hw : 0 ≤ weight) :
    0 ≤ targetReduction A z x weight := by
  rw [target_reduction_eq hA z x hw]
  exact mul_nonneg (div_nonneg hw (nonnegative_weight_denominator_pos hA x hw).le) (sq_nonneg _)

/-- A positive-weight row can have zero benefit for the specified target. -/
theorem target_reduction_zero_iff {A : Matrix n n ℝ} (hA : A.PosDef)
    (z x : n → ℝ) {weight : ℝ} (hw : 0 < weight) :
    targetReduction A z x weight = 0 ↔ crossLeverage A z x = 0 := by
  rw [target_reduction_eq hA z x hw.le]
  have hfactor : 0 < weight / denominator A x weight :=
    div_pos hw (nonnegative_weight_denominator_pos hA x hw.le)
  constructor
  · intro h
    by_contra hn
    have hp := mul_pos hfactor (sq_pos_of_ne_zero hn)
    linarith
  · intro h
    simp [h]

/-- A one-row information determinant factors through the candidate row's own leverage. -/
theorem determinant_update {A : Matrix n n ℝ} (hA : A.PosDef)
    (x : n → ℝ) (weight : ℝ) :
    (updatedPrecision A x weight).det = A.det * denominator A x weight := by
  have outer : replicateCol Unit (weight • x) * replicateRow Unit x =
      weight • vecMulVec x x := by
    ext i j
    simp [Matrix.mul_apply, vecMulVec_apply, smul_eq_mul, mul_assoc]
  have col : A⁻¹ * replicateCol Unit (weight • x) =
      replicateCol Unit (A⁻¹ *ᵥ (weight • x)) := by
    ext i j
    rfl
  have invertible : IsUnit A.det := (Matrix.isUnit_iff_isUnit_det A).mp hA.isUnit
  rw [updatedPrecision, ← outer, Matrix.det_add_replicateCol_mul_replicateRow invertible,
    Matrix.mul_assoc, col, Matrix.det_unique (n := Unit), Matrix.add_apply, Matrix.one_apply_eq,
    Matrix.replicateRow_mul_replicateCol_apply]
  rw [Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul]
  rfl

/-- Exact incremental D-opt objective for a nonnegative observation weight. -/
theorem log_gain_eq {A : Matrix n n ℝ} (hA : A.PosDef)
    (x : n → ℝ) {weight : ℝ} (hw : 0 ≤ weight) :
    logGain A x weight = Real.log (denominator A x weight) := by
  unfold logGain
  rw [determinant_update hA x weight, Real.log_mul hA.det_pos.ne'
    (nonnegative_weight_denominator_pos hA x hw).ne']
  ring

/-- At equal positive weight, D-opt prefers exactly the larger candidate leverage. -/
theorem log_gain_order_iff_candidate_leverage {A : Matrix n n ℝ} (hA : A.PosDef)
    (x y : n → ℝ) {weight : ℝ} (hw : 0 < weight) :
    logGain A x weight < logGain A y weight ↔ leverage A x < leverage A y := by
  rw [log_gain_eq hA x hw.le, log_gain_eq hA y hw.le, Real.log_lt_log_iff
    (nonnegative_weight_denominator_pos hA x hw.le)
    (nonnegative_weight_denominator_pos hA y hw.le)]
  unfold denominator
  rw [add_lt_add_iff_left, mul_lt_mul_left hw]

/-- Information from an earlier row cannot improve a later fixed D-opt increment. -/
theorem later_log_gain_le {A : Matrix n n ℝ} (hA : A.PosDef)
    (x y : n → ℝ) {first second : ℝ} (hfirst : 0 ≤ first) (hsecond : 0 ≤ second) :
    logGain (updatedPrecision A x first) y second ≤ logGain A y second := by
  have hA' := insertion_posDef hA x hfirst
  rw [log_gain_eq hA' y hsecond, log_gain_eq hA y hsecond, Real.log_le_log_iff
    (nonnegative_weight_denominator_pos hA' y hsecond)
    (nonnegative_weight_denominator_pos hA y hsecond)]
  have hle : leverage (updatedPrecision A x first) y ≤ leverage A y :=
    sub_nonneg.mp (target_reduction_nonneg hA y x hfirst)
  exact add_le_add_left (mul_le_mul_of_nonneg_left hle hsecond) 1

/-- A row can create cross-leverage between directions that previously had none. -/
theorem cross_leverage_update {A : Matrix n n ℝ} (hA : A.PosDef)
    (z y x : n → ℝ) {weight : ℝ} (hw : 0 ≤ weight) :
    crossLeverage (updatedPrecision A x weight) z y =
      crossLeverage A z y - (weight / denominator A x weight) *
        crossLeverage A z x * crossLeverage A y x := by
  let u := A⁻¹ *ᵥ x
  have product : vecMulVec u u *ᵥ y = (u ⬝ᵥ y) • u := by
    ext i
    simp [Matrix.vecMulVec_mulVec, Pi.smul_apply, smul_eq_mul, mul_comm]
  unfold crossLeverage
  rw [rank_one_inverse_update hA x weight (nonnegative_weight_denominator_pos hA x hw),
    sub_mulVec, smul_mulVec, product, dotProduct_sub, dotProduct_smul, dotProduct_smul,
    smul_eq_mul, smul_eq_mul, dotProduct_comm u y]
  dsimp [u]
  ring

/-- At zero previous right-hand side, negating a response negates the predicted held margin. -/
theorem opposite_observed_response_opposite_prediction
    (A : Matrix n n ℝ) (z x : n → ℝ) (weight response : ℝ) :
    z ⬝ᵥ ((updatedPrecision A x weight)⁻¹ *ᵥ ((weight * (-response)) • x)) =
      -(z ⬝ᵥ ((updatedPrecision A x weight)⁻¹ *ᵥ ((weight * response) • x))) := by
  rw [mul_neg, neg_smul, mulVec_neg, dotProduct_neg]

def pair (a b : ℝ) : Fin 2 → ℝ := fun i => if i = 0 then a else b

theorem pair_dot (a b c d : ℝ) : pair a b ⬝ᵥ pair c d = a*c + b*d := by
  rw [dotProduct, Fin.sum_univ_two]
  rfl

theorem identity_leverage (x : n → ℝ) : leverage (1 : Matrix n n ℝ) x = x ⬝ᵥ x := by
  simp [leverage]

theorem identity_cross_leverage (z x : n → ℝ) :
    crossLeverage (1 : Matrix n n ℝ) z x = z ⬝ᵥ x := by
  simp [crossLeverage]

/-- A larger D-opt gain can leave greater uncertainty in exactly the held direction. -/
theorem d_opt_and_target_disagree :
    let A : Matrix (Fin 2) (Fin 2) ℝ := 1
    let z := pair 0 1
    let x := pair 2 0
    let y := pair 0 1
    logGain A x 1 = Real.log 5 ∧ logGain A y 1 = Real.log 2 ∧
    leverage (updatedPrecision A x 1) z = 1 ∧
    leverage (updatedPrecision A y 1) z = 1/2 ∧
    logGain A y 1 < logGain A x 1 ∧
    leverage (updatedPrecision A y 1) z < leverage (updatedPrecision A x 1) z := by
  dsimp only
  have hA : (1 : Matrix (Fin 2) (Fin 2) ℝ).PosDef := Matrix.PosDef.one
  have hden (x : Fin 2 → ℝ) : 0 < denominator (1 : Matrix (Fin 2) (Fin 2) ℝ) x 1 :=
    nonnegative_weight_denominator_pos hA x (by norm_num)
  have lx : logGain (1 : Matrix (Fin 2) (Fin 2) ℝ) (pair 2 0) 1 = Real.log 5 := by
    rw [log_gain_eq hA _ (by norm_num)]
    norm_num [denominator, identity_leverage, pair_dot, pair]
  have ly : logGain (1 : Matrix (Fin 2) (Fin 2) ℝ) (pair 0 1) 1 = Real.log 2 := by
    rw [log_gain_eq hA _ (by norm_num)]
    norm_num [denominator, identity_leverage, pair_dot, pair]
  have vx : leverage (updatedPrecision (1 : Matrix (Fin 2) (Fin 2) ℝ) (pair 2 0) 1)
      (pair 0 1) = 1 := by
    rw [predictive_leverage_update hA _ _ _ (hden _)]
    simp only [inv_one, one_mulVec]
    norm_num [denominator, identity_leverage, pair_dot, pair]
  have vy : leverage (updatedPrecision (1 : Matrix (Fin 2) (Fin 2) ℝ) (pair 0 1) 1)
      (pair 0 1) = 1/2 := by
    rw [predictive_leverage_update hA _ _ _ (hden _)]
    simp only [inv_one, one_mulVec]
    norm_num [denominator, identity_leverage, pair_dot, pair]
  exact ⟨lx, ly, vx, vy, by rw [lx, ly]; exact Real.log_lt_log (by norm_num) (by norm_num),
    by rw [vx, vy]; norm_num⟩

/-- Held-direction reduction can increase after another row, unlike incremental logdet. -/
theorem target_reduction_can_increase_after_bridge :
    let A : Matrix (Fin 2) (Fin 2) ℝ := 1
    let z := pair 0 1
    let x := pair 1 0
    let y := pair 1 1
    targetReduction A z x 1 = 0 ∧ targetReduction (updatedPrecision A y 1) z x 1 = 1/15 := by
  dsimp only
  let A : Matrix (Fin 2) (Fin 2) ℝ := 1
  let z := pair 0 1
  let x := pair 1 0
  let y := pair 1 1
  let next := updatedPrecision A y 1
  have hA : A.PosDef := Matrix.PosDef.one
  have hnext : next.PosDef := insertion_posDef hA y (by norm_num)
  have dx : leverage next x = 2/3 := by
    unfold next
    rw [predictive_leverage_update hA x y 1 (nonnegative_weight_denominator_pos hA y (by norm_num))]
    norm_num [A, x, y, denominator, identity_leverage, pair_dot, pair]
  have cross : crossLeverage next z x = -1/3 := by
    unfold next
    rw [cross_leverage_update hA z x y (by norm_num)]
    norm_num [A, z, x, y, denominator, identity_leverage, identity_cross_leverage, pair_dot, pair]
  change targetReduction A z x 1 = 0 ∧ targetReduction next z x 1 = 1/15
  constructor
  · rw [target_reduction_eq hA _ _ (by norm_num)]
    norm_num [A, z, x, denominator, identity_leverage, identity_cross_leverage, pair_dot, pair]
  · rw [target_reduction_eq hnext _ _ (by norm_num), cross, denominator, dx]
    norm_num

/-- The same one-row information can yield opposite nonzero held rankings under opposite labels. -/
theorem fixed_geometry_opposite_response_ranking :
    let A : Matrix (Fin 2) (Fin 2) ℝ := 1
    let x := pair 0 1
    x ⬝ᵥ ((updatedPrecision A x 1)⁻¹ *ᵥ ((1 : ℝ) • x)) = 1/2 ∧
    x ⬝ᵥ ((updatedPrecision A x 1)⁻¹ *ᵥ ((-1 : ℝ) • x)) = -1/2 := by
  dsimp only
  let A : Matrix (Fin 2) (Fin 2) ℝ := 1
  let x := pair 0 1
  have hA : A.PosDef := Matrix.PosDef.one
  have hden : 0 < denominator A x 1 := nonnegative_weight_denominator_pos hA x (by norm_num)
  have one_response :
      x ⬝ᵥ ((updatedPrecision A x 1)⁻¹ *ᵥ ((1 : ℝ) • x)) = 1/2 := by
    have h := predictive_mean_update hA x x (0 : Fin 2 → ℝ) 1 1 hden
    simp only [zero_add, mulVec_zero, dotProduct_zero, sub_zero, mul_one] at h
    rw [h]
    norm_num [A, x, denominator, identity_leverage, pair_dot, pair]
  refine ⟨one_response, ?_⟩
  change x ⬝ᵥ ((updatedPrecision A x 1)⁻¹ *ᵥ ((-1 : ℝ) • x)) = -1/2
  have h := opposite_observed_response_opposite_prediction A x x 1 1
  simp only [one_mul] at h
  rw [h, one_response]
  ring

end KAM.BridgeInformation
