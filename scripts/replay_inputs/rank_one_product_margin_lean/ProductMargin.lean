import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open Matrix
open scoped Matrix InnerProductSpace

namespace ProductMargin

section Dual

variable {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
  [FiniteDimensional ℝ X] [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  [FiniteDimensional ℝ Y]

/-- A transpose lift with least Euclidean norm among all lifts of the same direction. -/
def LeastDual (L : X →ₗ[ℝ] Y) (q : X) (u : Y) : Prop :=
  L.adjoint u = q ∧ ∀ v, L.adjoint v = q → ‖u‖ ≤ ‖v‖

private theorem orthogonalRange (L : X →ₗ[ℝ] Y) :
    (LinearMap.range L)ᗮ = LinearMap.ker L.adjoint := by
  letI := FiniteDimensional.complete ℝ X
  letI := FiniteDimensional.complete ℝ Y
  have h := ContinuousLinearMap.orthogonal_range L.toContinuousLinearMap
  rw [← LinearMap.adjoint_toContinuousLinearMap] at h
  exact h

/-- Least-norm lifts are exactly the transpose lifts in the forward range. -/
theorem leastDual_iff (L : X →ₗ[ℝ] Y) (q : X) (u : Y) :
    LeastDual L q u ↔ L.adjoint u = q ∧ u ∈ LinearMap.range L := by
  constructor
  · rintro ⟨hu, hmin⟩
    obtain ⟨v, hv, z, hz, huv⟩ := (LinearMap.range L).exists_add_mem_mem_orthogonal u
    have ho := Submodule.inner_right_of_mem_orthogonal hv hz
    rw [orthogonalRange L, LinearMap.mem_ker] at hz
    have hvq : L.adjoint v = q := by simpa [huv, hz] using hu
    obtain hn := hmin v hvq
    have hs : ‖u‖ ^ 2 = ‖v‖ ^ 2 + ‖z‖ ^ 2 := by rw [huv, norm_add_sq_real, ho]; ring
    have hsq : ‖u‖ ^ 2 ≤ ‖v‖ ^ 2 := (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).2 hn
    have hz0 : ‖z‖ = 0 := by nlinarith [sq_nonneg ‖z‖]
    exact ⟨hu, by simpa [huv, norm_eq_zero.mp hz0] using hv⟩
  · rintro ⟨hu, hrange⟩
    refine ⟨hu, fun v hv => ?_⟩
    have hz : v - u ∈ (LinearMap.range L)ᗮ := by
      rw [orthogonalRange, LinearMap.mem_ker, map_sub, hv, hu, sub_self]
    have ho := Submodule.inner_right_of_mem_orthogonal hrange hz
    have hs : ‖v‖ ^ 2 = ‖u‖ ^ 2 + ‖v - u‖ ^ 2 := calc
      ‖v‖ ^ 2 = ‖u + (v - u)‖ ^ 2 := by rw [add_comm u, sub_add_cancel]
      _ = _ := by rw [norm_add_sq_real, ho]; ring
    exact (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).1 (by nlinarith [sq_nonneg ‖v-u‖])

/-- Every covered raw direction admits a least-norm dual. -/
theorem exists_leastDual_iff (L : X →ₗ[ℝ] Y) (q : X) :
    (∃ u, LeastDual L q u) ↔ q ∈ LinearMap.range L.adjoint := by
  constructor
  · rintro ⟨u, hu, _⟩
    exact ⟨u, hu⟩
  · rintro ⟨w, rfl⟩
    obtain ⟨u, hu, z, hz, hw⟩ := (LinearMap.range L).exists_add_mem_mem_orthogonal w
    rw [orthogonalRange L, LinearMap.mem_ker] at hz
    exact ⟨u, (leastDual_iff L _ _).2 ⟨by simp [hw, hz], hu⟩⟩

/-- An uncovered direction pairs positively with a forward-null raw vector. -/
theorem uncovered_null (L : X →ₗ[ℝ] Y) {q : X}
    (hq : q ∉ LinearMap.range L.adjoint) : ∃ x, L x = 0 ∧ 0 < ⟪q, x⟫_ℝ := by
  obtain ⟨p, hp, x, hx, hpx⟩ := (LinearMap.range L.adjoint).exists_add_mem_mem_orthogonal q
  have ho := Submodule.inner_right_of_mem_orthogonal hp hx
  rw [orthogonalRange L.adjoint, LinearMap.adjoint_adjoint, LinearMap.mem_ker] at hx
  have hne : x ≠ 0 := by
    intro hx0
    exact hq (by simpa [hpx, hx0] using hp)
  refine ⟨x, hx, ?_⟩
  rw [hpx, inner_add_left, ho, zero_add, real_inner_self_eq_norm_sq]
  exact pow_pos (norm_pos_iff.mpr hne) _

end Dual

section Matrices

variable {I J U V : Type*} [Fintype I] [Fintype J] [Fintype U] [Fintype V]

noncomputable local instance {T : Type*} : DecidableEq T := Classical.decEq T

abbrev Vec (I : Type*) := EuclideanSpace ℝ I

/-- The product of the two reference-coordinate transforms applied to a raw score matrix. -/
noncomputable def grid (A : Matrix U I ℝ) (W : Matrix I J ℝ) (B : Matrix V J ℝ) :
    Matrix U V ℝ := A * W * Bᵀ

noncomputable def outer (x : Vec I) (y : Vec J) : Matrix I J ℝ :=
  Matrix.vecMulVec (WithLp.ofLp x) (WithLp.ofLp y)

noncomputable def score (W : Matrix I J ℝ) (q : Vec I) (d : Vec J) : ℝ :=
  WithLp.ofLp q ⬝ᵥ (W *ᵥ WithLp.ofLp d)

noncomputable def flatten (Z : Matrix I J ℝ) : Vec (I × J) :=
  WithLp.toLp 2 (fun p => Z p.1 p.2)

/-- Frobenius norm of the observed grid. Normalized product weights are in the maps. -/
noncomputable def observedNorm (Z : Matrix I J ℝ) : ℝ := ‖flatten Z‖

private theorem inner_eq_dot (x y : Vec I) :
    ⟪x, y⟫_ℝ = WithLp.ofLp x ⬝ᵥ WithLp.ofLp y := by
  rw [← WithLp.toLp_ofLp 2 x, ← WithLp.toLp_ofLp 2 y, EuclideanSpace.inner_toLp_toLp]
  simp [dotProduct_comm]

private theorem adjoint_apply (A : Matrix U I ℝ) (u : Vec U) :
    WithLp.ofLp (A.toEuclideanLin.adjoint u) = Aᵀ *ᵥ WithLp.ofLp u := by
  rw [← Matrix.toEuclideanLin_conjTranspose_eq_adjoint, Matrix.ofLp_toEuclideanLin_apply]
  simp

theorem covered_score (A : Matrix U I ℝ) (W : Matrix I J ℝ) (B : Matrix V J ℝ)
    (u : Vec U) (v : Vec V) :
    score W (A.toEuclideanLin.adjoint u) (B.toEuclideanLin.adjoint v) = score (grid A W B) u v := by
  rw [score, score, grid, adjoint_apply, adjoint_apply, ← Matrix.mulVec_mulVec,
    ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec (WithLp.ofLp u) A,
    ← Matrix.vecMul_transpose Aᵀ (WithLp.ofLp u), Matrix.transpose_transpose]

omit [Fintype U] [Fintype V] in
theorem observed_outer (A : Matrix U I ℝ) (B : Matrix V J ℝ) (x : Vec I) (y : Vec J) :
    grid A (outer x y) B = outer (A.toEuclideanLin x) (B.toEuclideanLin y) := by
  simp only [grid, outer, Matrix.mul_vecMulVec, Matrix.vecMulVec_mul, Matrix.vecMul_transpose,
    Matrix.ofLp_toEuclideanLin_apply]

omit [Fintype I] in
private theorem rank_outer (x : Vec I) (y : Vec J) : (outer x y).rank ≤ 1 := by
  exact Matrix.rank_vecMulVec_le _ _

private theorem score_eq_inner (Z : Matrix I J ℝ) (q : Vec I) (d : Vec J) :
    score Z q d = ⟪flatten Z, flatten (outer q d)⟫_ℝ := by
  rw [inner_eq_dot]
  simp only [score, flatten, WithLp.ofLp_toLp, dotProduct, Fintype.sum_prod_type, Matrix.mulVec,
    Finset.mul_sum, outer, Matrix.vecMulVec_apply]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

private theorem observedNorm_outer (q : Vec I) (d : Vec J) :
    observedNorm (outer q d) = ‖q‖ * ‖d‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (mul_nonneg (norm_nonneg _) (norm_nonneg _))).1
  change ‖flatten (outer q d)‖ ^ 2 = (‖q‖ * ‖d‖)^2
  rw [mul_pow, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq q,
    EuclideanSpace.norm_sq_eq d]
  simp only [Real.norm_eq_abs, sq_abs]
  change (∑ p : I × J, (WithLp.ofLp q p.1 * WithLp.ofLp d p.2) ^ 2) =
    (∑ i, (WithLp.ofLp q i) ^ 2) * (∑ j, (WithLp.ofLp d j) ^ 2)
  simp only [Fintype.sum_prod_type, mul_pow]
  rw [Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]

private theorem score_outer (x q : Vec I) (y d : Vec J) :
    score (outer x y) q d = ⟪q, x⟫_ℝ * ⟪y, d⟫_ℝ := by
  rw [inner_eq_dot, inner_eq_dot]
  simp only [score, outer, Matrix.vecMulVec_mulVec]
  rw [dotProduct_smul]
  simp

/-- Squared norm is the product-weighted mean squared score when each family of squared weights
    sums to one. The identity itself also holds for unnormalized nonnegative weights. -/
theorem squared_observedNorm_weighted (Q : Matrix U I ℝ) (K : Matrix V J ℝ)
    (W : Matrix I J ℝ) (a : U → ℝ) (b : V → ℝ) :
    observedNorm (grid (Matrix.diagonal a * Q) W (Matrix.diagonal b * K)) ^ 2 =
      ∑ i, ∑ j, (a i) ^ 2 * (b j) ^ 2 * (grid Q W K i j) ^ 2 := by
  rw [observedNorm, EuclideanSpace.norm_sq_eq]
  simp only [Real.norm_eq_abs, sq_abs]
  change (∑ p : U × V, (grid (Matrix.diagonal a * Q) W (Matrix.diagonal b * K) p.1 p.2)^2) = _
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  change ((((Matrix.diagonal a * Q) * W * (Matrix.diagonal b * K)ᵀ) i j) ^ 2) =
    (a i) ^ 2 * (b j) ^ 2 * ((Q * W * Kᵀ) i j) ^ 2
  rw [Matrix.transpose_mul, Matrix.diagonal_transpose,
    ← Matrix.mul_assoc ((Matrix.diagonal a * Q) * W), Matrix.mul_diagonal,
    Matrix.mul_assoc (Matrix.diagonal a) Q W,
    Matrix.mul_assoc (Matrix.diagonal a) (Q * W) Kᵀ, Matrix.diagonal_mul]
  ring

/-- Every score update obeys the transfer bound. The duals here need not be optimal. -/
theorem absolute_bound (A : Matrix U I ℝ) (B : Matrix V J ℝ) (W : Matrix I J ℝ)
    {q : Vec I} {d : Vec J} {u : Vec U} {v : Vec V}
    (hq : A.toEuclideanLin.adjoint u = q) (hd : B.toEuclideanLin.adjoint v = d) :
    |score W q d| ≤ observedNorm (grid A W B) * (‖u‖ * ‖v‖) := by
  rw [← hq, ← hd, covered_score, score_eq_inner, ← observedNorm_outer]
  exact abs_real_inner_le_norm _ _

/-- With least-norm duals the bound is exact, already among rank-at-most-one matrices. -/
theorem rankOne_attainable_iff (A : Matrix U I ℝ) (B : Matrix V J ℝ)
    {q : Vec I} {d : Vec J} {u : Vec U} {v : Vec V} (hu : LeastDual A.toEuclideanLin q u)
    (hv : LeastDual B.toEuclideanLin d v) {ε t : ℝ} (hε : 0 ≤ ε) :
    (∃ W : Matrix I J ℝ, W.rank ≤ 1 ∧ observedNorm (grid A W B) ≤ ε ∧ score W q d = t) ↔
      |t| ≤ ε * (‖u‖ * ‖v‖) := by
  constructor
  · rintro ⟨W, -, hW, rfl⟩
    exact (absolute_bound A B W hu.1 hv.1).trans
      (mul_le_mul_of_nonneg_right hW (mul_nonneg (norm_nonneg _) (norm_nonneg _)))
  · intro ht
    let c := ‖u‖ * ‖v‖
    have hc : 0 ≤ c := mul_nonneg (norm_nonneg _) (norm_nonneg _)
    by_cases hc0 : c = 0
    · change |t| ≤ ε * c at ht
      have ht0 : t = 0 := by simpa [hc0] using ht
      refine ⟨0, by simp, ?_, ?_⟩
      · rw [grid, Matrix.mul_zero, Matrix.zero_mul, observedNorm, flatten]
        change ‖WithLp.toLp 2 (0 : U × V → ℝ)‖ ≤ ε
        simpa using hε
      · simp [score, ht0]
    · obtain ⟨x, hx⟩ := ((leastDual_iff _ _ _).1 hu).2
      obtain ⟨y, hy⟩ := ((leastDual_iff _ _ _).1 hv).2
      let a := t / c ^ 2
      have hcpos : 0 < c := lt_of_le_of_ne hc (Ne.symm hc0)
      have hgrid : grid A (outer (a • x) y) B = outer (a • u) v := by
        rw [observed_outer, map_smul, hx, hy]
      refine ⟨outer (a • x) y, rank_outer _ _, ?_, ?_⟩
      · rw [hgrid, observedNorm_outer, norm_smul, Real.norm_eq_abs, mul_assoc]
        change |a| * c ≤ ε
        rw [show |a| * c = |t| / c by
          dsimp [a]; rw [abs_div, abs_of_nonneg (sq_nonneg c)]; field_simp]
        exact (div_le_iff₀ hcpos).2 ht
      · rw [← hu.1, ← hv.1, covered_score, hgrid, score_outer, real_inner_smul_right,
          real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq]
        rw [show a * ‖u‖ ^ 2 * ‖v‖ ^ 2 = a * c ^ 2 by dsimp [c]; ring]
        exact div_mul_cancel₀ _ (pow_ne_zero _ hc0)

/-- For nonzero dual product, the least observed norm for a prescribed margin is attained. -/
theorem rankOne_at_exact_required_norm (A : Matrix U I ℝ) (B : Matrix V J ℝ)
    {q : Vec I} {d : Vec J} {u : Vec U} {v : Vec V} (hu : LeastDual A.toEuclideanLin q u)
    (hv : LeastDual B.toEuclideanLin d v) (h : 0 < ‖u‖ * ‖v‖) (t : ℝ) :
    ∃ W : Matrix I J ℝ, W.rank ≤ 1 ∧
      observedNorm (grid A W B) = |t| / (‖u‖ * ‖v‖) ∧ score W q d = t := by
  have hε : 0 ≤ |t| / (‖u‖ * ‖v‖) := div_nonneg (abs_nonneg _) h.le
  obtain ⟨W, hRank, hUpper, hScore⟩ := (rankOne_attainable_iff A B hu hv hε).2
    (le_of_eq (div_mul_cancel₀ |t| h.ne').symm)
  have hLower : |t| ≤ observedNorm (grid A W B) * (‖u‖ * ‖v‖) := by
    simpa only [hScore] using absolute_bound A B W hu.1 hv.1
  exact ⟨W, hRank, le_antisymm hUpper ((div_le_iff₀ h).2 hLower), hScore⟩

/-- Either absent raw direction yields any prescribed margin with zero observed grid, provided
    the other factor is nonzero. A rank-at-most-one witness suffices. -/
theorem rankOne_uncovered (A : Matrix U I ℝ) (B : Matrix V J ℝ)
    {q : Vec I} {d : Vec J} (h : (q ∉ LinearMap.range A.toEuclideanLin.adjoint ∧ d ≠ 0) ∨
      (d ∉ LinearMap.range B.toEuclideanLin.adjoint ∧ q ≠ 0)) (t : ℝ) :
    ∃ W : Matrix I J ℝ, W.rank ≤ 1 ∧ grid A W B = 0 ∧ score W q d = t := by
  rcases h with ⟨hq, hd⟩ | ⟨hd, hq⟩
  · obtain ⟨x, hx, hqx⟩ := uncovered_null A.toEuclideanLin hq
    let a := t / (⟪q,x⟫_ℝ * ‖d‖ ^ 2)
    have hne := mul_ne_zero hqx.ne' (pow_ne_zero 2 (norm_pos_iff.mpr hd).ne')
    refine ⟨outer (a • x) d, rank_outer _ _, ?_, ?_⟩
    · rw [observed_outer, map_smul, hx, smul_zero]
      simp [outer]
    · rw [score_outer, real_inner_smul_right, real_inner_self_eq_norm_sq, mul_assoc]
      exact div_mul_cancel₀ _ hne
  · obtain ⟨y, hy, hdy⟩ := uncovered_null B.toEuclideanLin hd
    let a := t / (‖q‖ ^ 2 * ⟪d,y⟫_ℝ)
    have hne := mul_ne_zero (pow_ne_zero 2 (norm_pos_iff.mpr hq).ne') hdy.ne'
    refine ⟨outer q (a • y), rank_outer _ _, ?_, ?_⟩
    · rw [observed_outer, map_smul, hy, smul_zero]
      ext i j
      simp [outer, Matrix.vecMulVec_apply]
    · rw [score_outer, real_inner_smul_left, real_inner_comm d y, real_inner_self_eq_norm_sq]
      rw [mul_left_comm]
      exact div_mul_cancel₀ _ hne

/-- A zero raw factor makes every margin identically zero, independent of coverage. -/
theorem score_zero_of_zero_factor (W : Matrix I J ℝ) {q : Vec I} {d : Vec J}
    (h : q = 0 ∨ d = 0) : score W q d = 0 := by
  rcases h with rfl | rfl <;> simp [score]

end Matrices

end ProductMargin
