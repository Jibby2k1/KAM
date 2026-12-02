import GaussianRidgeUpdate

/-! Algebra of replacing one observed feature row and refitting a fixed prefix. -/

namespace KAM.PrefixRidgeFeatureDrift

open Matrix
open scoped Matrix

variable {n m : Type*} [Fintype n] [DecidableEq n]

noncomputable def replacedGram (A : Matrix n n ℝ) (h u : n → ℝ) : Matrix n n ℝ :=
  A + vecMulVec (h+u) (h+u) - vecMulVec h h

noncomputable def forcing (h u : n → ℝ) (y : ℝ) (w : n → ℝ) : n → ℝ :=
  (y - h ⬝ᵥ w) • u - (u ⬝ᵥ w) • (h+u)

noncomputable def prefixDesign (feature : ℕ → n → ℝ) (k : ℕ) : Matrix (Fin k) n ℝ :=
  fun i j => feature i.val j

noncomputable def prefixLabel (label : ℕ → ℝ) (k : ℕ) : Fin k → ℝ := fun i => label i.val

noncomputable def prefixGram (penalty : ℝ) (feature : ℕ → n → ℝ) (k : ℕ) : Matrix n n ℝ :=
  penalty • (1 : Matrix n n ℝ) + (prefixDesign feature k)ᵀ * prefixDesign feature k

noncomputable def prefixRhs (feature : ℕ → n → ℝ) (label : ℕ → ℝ) (k : ℕ) : n → ℝ :=
  (prefixDesign feature k)ᵀ *ᵥ prefixLabel label k

noncomputable def prefixRefit (penalty : ℝ) (feature : ℕ → n → ℝ) (label : ℕ → ℝ) (k : ℕ) : n → ℝ :=
  (prefixGram penalty feature k)⁻¹ *ᵥ prefixRhs feature label k

omit [DecidableEq n] in
private theorem outer_mulVec (u v z : n → ℝ) : vecMulVec u v *ᵥ z = (v ⬝ᵥ z) • u := by
  ext i
  simp [Matrix.vecMulVec_mulVec, Pi.smul_apply, smul_eq_mul, mul_comm]

private theorem posDef_left_solution {A : Matrix n n ℝ} (hA : A.PosDef) {b w : n → ℝ}
    (hw : A *ᵥ w = b) : A⁻¹ *ᵥ b = w := by
  rw [← hw, mulVec_mulVec,
    Matrix.nonsing_inv_mul A ((Matrix.isUnit_iff_isUnit_det A).mp hA.isUnit),one_mulVec]

private theorem posDef_right_solution {A : Matrix n n ℝ} (hA : A.PosDef) (b : n → ℝ) :
    A *ᵥ (A⁻¹ *ᵥ b) = b := by
  rw [mulVec_mulVec, Matrix.mul_nonsing_inv A ((Matrix.isUnit_iff_isUnit_det A).mp hA.isUnit),one_mulVec]

omit [DecidableEq n] in
/-- Applying the new precision to the old weights isolates both linear changes
    from the one-row outer product. -/
theorem replacement_applied_to_old_weights (A : Matrix n n ℝ) (h u w : n → ℝ) :
    replacedGram A h u *ᵥ w = A *ᵥ w + (h ⬝ᵥ w) • u + (u ⬝ᵥ w) • (h+u) := by
  rw [replacedGram, sub_mulVec, add_mulVec, outer_mulVec, outer_mulVec, add_dotProduct]
  ext i
  simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

omit [DecidableEq n] in
/-- Exact normal-system equation for the difference between the two refits. -/
theorem replacement_difference_system (A : Matrix n n ℝ) (b h u w w' : n → ℝ) (y : ℝ)
    (old : A *ᵥ w = b) (new : replacedGram A h u *ᵥ w' = b + y • u) :
    replacedGram A h u *ᵥ (w'-w) = forcing h u y w := by
  rw [mulVec_sub,new,replacement_applied_to_old_weights,old,forcing]
  ext i
  simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- Inversion of the new SPD precision gives the exact finite weight drift. -/
theorem feature_replacement_refit_difference (A : Matrix n n ℝ) (b h u w w' : n → ℝ) (y : ℝ)
    (old : A *ᵥ w = b) (new : replacedGram A h u *ᵥ w' = b+y • u)
    (positive_replacement : (replacedGram A h u).PosDef) :
    w'-w = (replacedGram A h u)⁻¹ *ᵥ forcing h u y w := by
  exact (posDef_left_solution positive_replacement (replacement_difference_system A b h u w w' y old new)).symm

/-- An actual existing row in a positively regularized Gram system may be
    replaced by any finite real row and the refit system remains SPD. -/
theorem positive_ridge_row_replacement [Fintype m] (other : Matrix m n ℝ) (h u : n → ℝ)
    (penalty : ℝ) (positive : 0 < penalty) :
    (replacedGram (penalty • (1 : Matrix n n ℝ) + otherᵀ * other + vecMulVec h h) h u).PosDef := by
  let x : Matrix Unit n ℝ := fun _ j => h j + u j
  have outer_eq : xᴴ * x = vecMulVec (h+u) (h+u) := by
    ext i j
    simp [Matrix.mul_apply,x,vecMulVec_apply]
  have outer_pos : (vecMulVec (h+u) (h+u)).PosSemidef :=
    outer_eq ▸ Matrix.posSemidef_conjTranspose_mul_self x
  have keep := (KAM.GaussianRidgeUpdate.ridge_precision_posDef other positive).add_posSemidef outer_pos
  have exact_replace : replacedGram (penalty • (1 : Matrix n n ℝ) + otherᵀ * other + vecMulVec h h) h u =
      penalty • (1 : Matrix n n ℝ) + otherᵀ * other + vecMulVec (h+u) (h+u) := by
    unfold replacedGram
    abel
  rw [exact_replace]
  exact keep

/-- The explicit finite formula for the difference of two canonical inverse
    refits, rather than an incremental optimizer step. -/
theorem canonical_replacement_refit_difference (A : Matrix n n ℝ) (b h u : n → ℝ) (y : ℝ)
    (old_spd : A.PosDef) (new_spd : (replacedGram A h u).PosDef) :
    ((replacedGram A h u)⁻¹ *ᵥ (b+y • u)) - (A⁻¹ *ᵥ b) =
      (replacedGram A h u)⁻¹ *ᵥ forcing h u y (A⁻¹ *ᵥ b) := by
  apply feature_replacement_refit_difference
  · exact posDef_right_solution old_spd b
  · exact posDef_right_solution new_spd _
  · exact new_spd

/-- Once the refit system is SPD, unchanged weights are equivalent to zero
    forcing. A perfectly fitted old row with u orthogonal to w is one case. -/
theorem replacement_unchanged_iff_forcing_zero (A : Matrix n n ℝ) (b h u w w' : n → ℝ) (y : ℝ)
    (old : A *ᵥ w = b) (new : replacedGram A h u *ᵥ w' = b+y • u)
    (new_spd : (replacedGram A h u).PosDef) :
    w'=w ↔ forcing h u y w = 0 := by
  constructor
  · intro eq
    have relation := replacement_difference_system A b h u w w' y old new
    rw [eq,sub_self,mulVec_zero] at relation
    exact relation.symm
  · intro zero
    have relation := feature_replacement_refit_difference A b h u w w' y old new new_spd
    rw [zero,mulVec_zero] at relation
    exact sub_eq_zero.mp relation

omit [DecidableEq n] in
/-- Scaling the feature perturbation yields an exact linear term and a
    quadratic correction in the forcing. The precision itself still moves. -/
theorem feature_drift_forcing_polynomial (h v w : n → ℝ) (y t : ℝ) :
    forcing h (t • v) y w =
      t • ((y-h ⬝ᵥ w) • v - (v ⬝ᵥ w) • h) - (t^2 * (v ⬝ᵥ w)) • v := by
  unfold forcing
  rw [dotProduct_comm (t • v) w,dotProduct_smul,smul_eq_mul,dotProduct_comm w v]
  ext i
  simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- A positive ridge penalty gives a unique normal-system solution for every
    finite observed prefix, even when the design is rank deficient. -/
theorem prefix_normal_system_unique (penalty : ℝ) (positive : 0 < penalty)
    (feature : ℕ → n → ℝ) (label : ℕ → ℝ) (k : ℕ) (w : n → ℝ) :
    prefixGram penalty feature k *ᵥ w = prefixRhs feature label k ↔
      w = prefixRefit penalty feature label k := by
  have hA : (prefixGram penalty feature k).PosDef :=
    KAM.GaussianRidgeUpdate.ridge_precision_posDef (prefixDesign feature k) positive
  constructor
  · intro old
    exact (posDef_left_solution hA old).symm
  · intro sol
    rw [sol,prefixRefit]
    exact posDef_right_solution hA _

/-- Assignments outside the observed prefix have no effect when its actual
    feature rows and labels agree. -/
theorem prefix_refit_no_future_dependence (penalty : ℝ) (k : ℕ) (feature feature' : ℕ → n → ℝ)
    (label label' : ℕ → ℝ) (all_rows : ∀ i < k, feature i = feature' i)
    (all_labels : ∀ i < k, label i = label' i) :
    prefixRefit penalty feature label k = prefixRefit penalty feature' label' k := by
  have rows : prefixDesign feature k = prefixDesign feature' k := by
    ext i j
    exact congrFun (all_rows i.val i.isLt) j
  have labels : prefixLabel label k = prefixLabel label' k := by
    funext i
    exact all_labels i.val i.isLt
  simp only [prefixRefit,prefixGram,prefixRhs,rows,labels]

/-- For the empty prefix, the canonical refit is the zero vector. -/
theorem empty_prefix_refit_zero (penalty : ℝ) (feature : ℕ → n → ℝ) (label : ℕ → ℝ) :
    prefixRefit penalty feature label 0 = 0 := by
  have no_rhs : prefixRhs feature label 0 = 0 := by
    ext i
    simp [prefixRhs,Matrix.mulVec,dotProduct]
  rw [prefixRefit,no_rhs,mulVec_zero]

end KAM.PrefixRidgeFeatureDrift
