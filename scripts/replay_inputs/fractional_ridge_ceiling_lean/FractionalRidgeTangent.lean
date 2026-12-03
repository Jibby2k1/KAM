import RidgeQuotaSpectral

namespace KAM.FractionalRidgeTangent

open Matrix RidgeQuotaSpectral
open scoped BigOperators

variable {D I T : Type*}

noncomputable def precision [Fintype I] (H0 : Matrix D D ℝ)
    (a : I → D → ℝ) (x : I → ℝ) : Matrix D D ℝ :=
  H0 + ∑ i, x i • vecMulVec (a i) (a i)

noncomputable def sensitivity [Fintype D] (a : I → D → ℝ) (z : T → D → ℝ) :
    Matrix T I ℝ :=
  Matrix.of fun t i => a i ⬝ᵥ z t

noncomputable def exposureMass [Fintype D] [Fintype I] [Fintype T]
    (a : I → D → ℝ) (x : I → ℝ) (z : T → D → ℝ) : ℝ :=
  ∑ i, x i * columnEnergy (sensitivity a z) i

noncomputable def baseTrial [Fintype D] [Fintype T] (H0 : Matrix D D ℝ)
    (b z : T → D → ℝ) : ℝ :=
  ∑ t, trial H0 (b t) (z t)

noncomputable def solution [Fintype D] [Fintype I] [DecidableEq D]
    (H0 : Matrix D D ℝ) (a : I → D → ℝ) (x : I → ℝ) (b : T → D → ℝ) :
    T → D → ℝ :=
  fun t => (precision H0 a x)⁻¹ *ᵥ b t

noncomputable def residual [Fintype D] [Fintype I] [Fintype T] [DecidableEq D]
    (H0 : Matrix D D ℝ) (a : I → D → ℝ) (b : T → D → ℝ) (x : I → ℝ) : ℝ :=
  ∑ t, b t ⬝ᵥ solution H0 a x b t

noncomputable def gain [Fintype D] [Fintype I] [Fintype T] [DecidableEq D]
    (H0 : Matrix D D ℝ) (a : I → D → ℝ) (b : T → D → ℝ) (x : I → ℝ) : ℝ :=
  residual H0 a b (fun _ => 0) - residual H0 a b x

theorem precision_symmetric [Fintype I] {H0 : Matrix D D ℝ} (hs : H0.IsSymm)
    (a : I → D → ℝ) (x : I → ℝ) :
    (precision H0 a x).IsSymm := by
  apply Matrix.IsSymm.ext
  intro j k
  simp only [precision, Matrix.add_apply, Matrix.sum_apply, Matrix.smul_apply,
    smul_eq_mul, Matrix.vecMulVec_apply, hs.apply j k]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [mul_comm (a i k) (a i j)]

private theorem quad_add [Fintype D] (A B : Matrix D D ℝ) (v : D → ℝ) :
    quad (A + B) v = quad A v + quad B v := by
  simp only [quad, add_mulVec, dotProduct_add]

private theorem quad_finset_sum [Fintype D] (s : Finset I)
    (f : I → Matrix D D ℝ) (v : D → ℝ) :
    quad (∑ i ∈ s, f i) v = ∑ i ∈ s, quad (f i) v := by
  classical
  induction s using Finset.induction with
  | empty => simp [quad]
  | insert i rest hi ih => simp only [Finset.sum_insert hi, quad_add, ih]

private theorem quad_rank_one [Fintype D] (a v : D → ℝ) (w : ℝ) :
    quad (w • vecMulVec a a) v = w * (a ⬝ᵥ v) ^ 2 := by
  have h : vecMulVec a a *ᵥ v = (a ⬝ᵥ v) • a := by
    ext i
    simp only [vecMulVec_mulVec, Pi.smul_apply, MulOpposite.smul_eq_mul_unop,
      MulOpposite.unop_op, smul_eq_mul]
    ring
  simp only [quad, smul_mulVec, h, dotProduct_smul, smul_eq_mul, dotProduct_comm v a]
  ring

theorem precision_quad [Fintype D] [Fintype I] (H0 : Matrix D D ℝ)
    (a : I → D → ℝ) (x : I → ℝ) (v : D → ℝ) :
    quad (precision H0 a x) v = quad H0 v + ∑ i, x i * (a i ⬝ᵥ v) ^ 2 := by
  simp only [precision, quad_add, quad_finset_sum, quad_rank_one]

theorem nonnegative_design_precision [Fintype D] [Fintype I] {H0 : Matrix D D ℝ}
    (h0 : H0.PosDef) (a : I → D → ℝ) (x : I → ℝ) (hx : ∀ i, 0 ≤ x i) :
    (precision H0 a x).PosDef := by
  have hs : H0.IsSymm := by
    change H0ᵀ = H0
    rw [← Matrix.conjTranspose_eq_transpose_of_trivial]
    exact h0.isHermitian.eq
  refine ⟨?_, ?_⟩
  · change (precision H0 a x)ᴴ = precision H0 a x
    rw [Matrix.conjTranspose_eq_transpose_of_trivial]
    exact (precision_symmetric hs a x).eq
  · intro v hv
    have hp : 0 < quad H0 v := by
      simpa only [TrivialStar.star_trivial] using h0.2 v hv
    change 0 < star v ⬝ᵥ (precision H0 a x *ᵥ v)
    rw [TrivialStar.star_trivial, ← show quad (precision H0 a x) v =
      v ⬝ᵥ (precision H0 a x *ᵥ v) from rfl, precision_quad]
    exact add_pos_of_pos_of_nonneg hp (Finset.sum_nonneg fun i _ => mul_nonneg (hx i) (sq_nonneg _))

private theorem exact_solution [Fintype D] [Fintype I] [DecidableEq D]
    {H0 : Matrix D D ℝ} (h0 : H0.PosDef) (a : I → D → ℝ) (x : I → ℝ)
    (hx : ∀ i, 0 ≤ x i) (b : T → D → ℝ) (t : T) :
    precision H0 a x *ᵥ solution H0 a x b t = b t := by
  have h := (Matrix.isUnit_iff_isUnit_det _).mp (nonnegative_design_precision h0 a x hx).isUnit
  unfold solution
  rw [mulVec_mulVec, mul_nonsing_inv _ h, one_mulVec]

private theorem design_quad_nonnegative [Fintype D] [Fintype I] {H0 : Matrix D D ℝ}
    (h0 : H0.PosDef) (a : I → D → ℝ) (x : I → ℝ) (hx : ∀ i, 0 ≤ x i)
    (v : D → ℝ) :
    0 ≤ quad (precision H0 a x) v := by
  simpa only [TrivialStar.star_trivial] using
    (nonnegative_design_precision h0 a x hx).posSemidef.2 v

theorem total_trial_affine [Fintype D] [Fintype I] [Fintype T]
    (H0 : Matrix D D ℝ) (a : I → D → ℝ) (b z : T → D → ℝ) (x : I → ℝ) :
    (∑ t, trial (precision H0 a x) (b t) (z t)) =
      baseTrial H0 b z - exposureMass a x z := by
  have ht (t : T) :
      trial (precision H0 a x) (b t) (z t) =
        trial H0 (b t) (z t) - ∑ i, x i * (a i ⬝ᵥ z t) ^ 2 := by
    simp only [trial, precision_quad]
    ring
  simp only [ht, baseTrial, exposureMass, Finset.sum_sub_distrib]
  congr 1
  rw [Finset.sum_comm]
  simp only [columnEnergy, sensitivity, Matrix.of_apply, Finset.mul_sum]

theorem residual_trial_gap [Fintype D] [Fintype I] [Fintype T] [DecidableEq D]
    {H0 : Matrix D D ℝ} (h0 : H0.PosDef) (a : I → D → ℝ)
    (b z : T → D → ℝ) (x : I → ℝ) (hx : ∀ i, 0 ≤ x i) :
    residual H0 a b x - (baseTrial H0 b z - exposureMass a x z) =
      ∑ t, quad (precision H0 a x) (z t - solution H0 a x b t) := by
  have hH := nonnegative_design_precision h0 a x hx
  have hs : (precision H0 a x).IsSymm := by
    change (precision H0 a x)ᵀ = precision H0 a x
    rw [← Matrix.conjTranspose_eq_transpose_of_trivial]
    exact hH.isHermitian.eq
  rw [← total_trial_affine H0 a b z x, residual, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro t _
  rw [variational_square hs (exact_solution h0 a x hx b t)]
  ring

theorem arbitrary_trial_gain_upper [Fintype D] [Fintype I] [Fintype T] [DecidableEq D]
    {H0 : Matrix D D ℝ} (h0 : H0.PosDef) (a : I → D → ℝ)
    (b z : T → D → ℝ) (y : I → ℝ) (hy : ∀ i, 0 ≤ y i) :
    gain H0 a b y ≤ residual H0 a b (fun _ => 0) - baseTrial H0 b z + exposureMass a y z := by
  have hg := residual_trial_gap h0 a b z y hy
  have hn : 0 ≤ ∑ t, quad (precision H0 a y) (z t - solution H0 a y b t) :=
    Finset.sum_nonneg fun t _ => design_quad_nonnegative h0 a y hy _
  unfold gain
  linarith

theorem exact_tangent_upper [Fintype D] [Fintype I] [Fintype T] [DecidableEq D]
    {H0 : Matrix D D ℝ} (h0 : H0.PosDef) (a : I → D → ℝ)
    (b : T → D → ℝ) (x y : I → ℝ) (hx : ∀ i, 0 ≤ x i) (hy : ∀ i, 0 ≤ y i) :
    gain H0 a b y ≤ gain H0 a b x +
      (∑ i, (y i - x i) * columnEnergy (sensitivity a (solution H0 a x b)) i) := by
  let z := solution H0 a x b
  have h := residual_trial_gap h0 a b z x hx
  simp only [z, sub_self, quad, mulVec_zero, dotProduct_zero, Finset.sum_const_zero] at h
  have hu := arbitrary_trial_gain_upper h0 a b z y hy
  simp only [sub_mul, Finset.sum_sub_distrib]
  change gain H0 a b y ≤ gain H0 a b x + (exposureMass a y z - exposureMass a x z)
  change residual H0 a b x - (baseTrial H0 b z - exposureMass a x z) = 0 at h
  exact hu.trans_eq (by unfold gain; linarith)

end KAM.FractionalRidgeTangent
