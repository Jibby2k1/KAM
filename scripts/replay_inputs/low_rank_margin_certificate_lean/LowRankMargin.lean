import Mathlib.Analysis.InnerProductSpace.Orthonormal
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped BigOperators InnerProductSpace

namespace KAM.LowRankMargin

variable {Q K : Type*}
  [NormedAddCommGroup Q] [InnerProductSpace ℝ Q]
  [NormedAddCommGroup K] [InnerProductSpace ℝ K]

/-- The residual score of orthogonal factors with real scale coefficients. -/
noncomputable def score {I : Type*} [Fintype I] (u : I → Q) (v : I → K)
    (s : I → ℝ) (q : Q) (k : K) : ℝ :=
  ∑ i, s i * ⟪q, u i⟫_ℝ * ⟪v i, k⟫_ℝ

/-- The nonnegative witness combination of signed comparison dyads. -/
noncomputable def witness {J : Type*} (T : Finset J) (weight : J → ℝ)
    (q : J → Q) (delta : J → K) (x : K) : Q :=
  ∑ j ∈ T, (weight j * ⟪x, delta j⟫_ℝ) • q j

noncomputable def surplus {J : Type*} (T : Finset J) (weight baseline target : J → ℝ) : ℝ :=
  ∑ j ∈ T, weight j * (target j - baseline j)

/-- Applying the factorized residual to a key vector. -/
noncomputable def applyFactor {I : Type*} [Fintype I] (u : I → Q) (v : I → K)
    (s : I → ℝ) (x : K) : Q :=
  ∑ i, (s i * ⟪v i, x⟫_ℝ) • u i

/-- Scoring the key contrast is the query inner product with the same applied residual. -/
theorem score_eq_inner_apply {I : Type*} [Fintype I] (u : I → Q) (v : I → K)
    (s : I → ℝ) (q : Q) (k : K) : score u v s q k = ⟪q, applyFactor u v s k⟫_ℝ := by
  simp only [score, applyFactor, inner_sum, real_inner_smul_right]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The squared Frobenius norm is the sum of squared scales in orthonormal factors. -/
theorem frobenius_eq_scales_sq {I J : Type*} [Fintype I] [Fintype J]
    (u : I → Q) (v : I → K) (s : I → ℝ) (b : OrthonormalBasis J ℝ K)
    (hu : Orthonormal ℝ u) (hv : Orthonormal ℝ v) :
    (∑ j, ‖applyFactor u v s (b j)‖ ^ 2) = ∑ i, s i ^ 2 := by
  have hn (x : K) : ‖applyFactor u v s x‖ ^ 2 = ∑ i, (s i * ⟪v i, x⟫_ℝ) ^ 2 := by
    rw [← real_inner_self_eq_norm_sq]
    simpa only [applyFactor, RCLike.conj_to_real, pow_two] using
      hu.inner_sum (fun i => s i * ⟪v i, x⟫_ℝ) (fun i => s i * ⟪v i, x⟫_ℝ) Finset.univ
  simp_rw [hn, mul_pow]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [← Finset.mul_sum]
  have hp : (∑ j, ⟪v i, b j⟫_ℝ ^ 2) = 1 := by
    simpa only [Real.norm_eq_abs, sq_abs, hv.norm_eq_one, one_pow] using b.sum_sq_norm_inner_left (v i)
  rw [hp, mul_one]

/-- The rank-sensitive test is the same linear functional as the weighted margin sum. -/
theorem score_pairing {I J : Type*} [Fintype I] (T : Finset J) (weight : J → ℝ)
    (q : J → Q) (delta : J → K) (u : I → Q) (v : I → K) (s : I → ℝ) :
    (∑ j ∈ T, weight j * score u v s (q j) (delta j)) =
      ∑ i, s i * ⟪u i, witness T weight q delta (v i)⟫_ℝ := by
  simp only [score, witness, inner_sum, real_inner_smul_right, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  rw [real_inner_comm (q j) (u i)]
  ring

/-- A fitting residual must realize at least the stated pairwise margin surplus. -/
theorem necessary_pairing {I J : Type*} [Fintype I] (T : Finset J)
    (weight baseline target : J → ℝ) (q : J → Q) (delta : J → K)
    (u : I → Q) (v : I → K) (s : I → ℝ)
    (nonnegative : ∀ j ∈ T, 0 ≤ weight j)
    (fits : ∀ j ∈ T, target j ≤ baseline j + score u v s (q j) (delta j)) :
    surplus T weight baseline target ≤ ∑ i, s i * ⟪u i, witness T weight q delta (v i)⟫_ℝ := by
  rw [← score_pairing]
  exact Finset.sum_le_sum fun j hj =>
    mul_le_mul_of_nonneg_left ((sub_le_iff_le_add'.2 (fits j hj))) (nonnegative j hj)

private theorem real_bessel {I : Type*} [Fintype I] {v : I → K}
    (hv : Orthonormal ℝ v) (p : K) : (∑ i, ⟪p, v i⟫_ℝ ^ 2) ≤ ‖p‖ ^ 2 := by
  have h := hv.sum_inner_products_le (s := Finset.univ) p
  simpa only [Real.norm_eq_abs, sq_abs, (real_inner_comm p _)] using h

omit [InnerProductSpace ℝ Q] in
/-- A supplied quadratic Gram envelope limits the captured orthogonal energy. -/
theorem captured_energy_bound {I J : Type*} [Fintype I] [Fintype J]
    (C : K → Q) {v : I → K} (hv : Orthonormal ℝ v) (tau : ℝ) (p : J → K)
    (envelope : ∀ x, ‖C x‖ ^ 2 ≤ tau * ‖x‖ ^ 2 + ∑ j, ⟪p j, x⟫_ℝ ^ 2) :
    (∑ i, ‖C (v i)‖ ^ 2) ≤ (Fintype.card I : ℝ) * tau + ∑ j, ‖p j‖ ^ 2 := by
  calc
    _ ≤ ∑ i, (tau * ‖v i‖ ^ 2 + ∑ j, ⟪p j, v i⟫_ℝ ^ 2) :=
      Finset.sum_le_sum fun i _ => envelope (v i)
    _ = (Fintype.card I : ℝ) * tau + ∑ j, ∑ i, ⟪p j, v i⟫_ℝ ^ 2 := by
      simp only [hv.norm_eq_one, one_pow, mul_one, Finset.sum_add_distrib, Finset.sum_const,
        Finset.card_univ, nsmul_eq_mul, add_left_cancel_iff]
      exact Finset.sum_comm
    _ ≤ _ := add_le_add_left (Finset.sum_le_sum fun j _ => real_bessel hv (p j)) _

omit [NormedAddCommGroup K] [InnerProductSpace ℝ K] in
/-- Cauchy-Schwarz over the scales, with a unit query frame bound per direction. -/
theorem pairing_le_captured {I : Type*} [Fintype I] (C : K → Q)
    (u : I → Q) (v : I → K) (s : I → ℝ) (hu : ∀ i, ‖u i‖ = 1) :
    (∑ i, s i * ⟪u i, C (v i)⟫_ℝ) ≤
      √(∑ i, s i ^ 2) * √(∑ i, ‖C (v i)‖ ^ 2) := by
  have h_i (i : I) : |⟪u i, C (v i)⟫_ℝ| ≤ ‖C (v i)‖ := by
    simpa only [hu i, one_mul] using abs_real_inner_le_norm (u i) (C (v i))
  have h_sq (i : I) : ⟪u i, C (v i)⟫_ℝ ^ 2 ≤ ‖C (v i)‖ ^ 2 := by
    rw [← sq_abs (⟪u i, C (v i)⟫_ℝ)]
    gcongr
    exact h_i i
  calc
    _ ≤ √(∑ i, s i ^ 2) * √(∑ i, ⟪u i, C (v i)⟫_ℝ ^ 2) :=
      Real.sum_mul_le_sqrt_mul_sqrt Finset.univ s fun i => ⟪u i, C (v i)⟫_ℝ
    _ ≤ _ := mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (Finset.sum_le_sum fun i _ => h_sq i))
      (Real.sqrt_nonneg _)

/-- A Gram-envelope witness gives a necessary scale-budget condition for any fitting factors. -/
theorem margin_le_gram_envelope {I J L : Type*} [Fintype I] [Fintype L]
    (T : Finset J) (weight baseline target : J → ℝ) (q : J → Q) (delta : J → K)
    (u : I → Q) (v : I → K) (s : I → ℝ)
    (hu : Orthonormal ℝ u) (hv : Orthonormal ℝ v)
    (B tau : ℝ) (p : L → K)
    (limit : √(∑ i, s i ^ 2) ≤ B)
    (nonnegative : ∀ j ∈ T, 0 ≤ weight j)
    (fits : ∀ j ∈ T, target j ≤ baseline j + score u v s (q j) (delta j))
    (envelope : ∀ x, ‖witness T weight q delta x‖ ^ 2 ≤ tau * ‖x‖ ^ 2 + ∑ j, ⟪p j, x⟫_ℝ ^ 2) :
    surplus T weight baseline target ≤ B * √((Fintype.card I : ℝ) * tau + ∑ j, ‖p j‖ ^ 2) := by
  let C := witness T weight q delta
  calc
    _ ≤ ∑ i, s i * ⟪u i, C (v i)⟫_ℝ := necessary_pairing T weight baseline target q delta u v s nonnegative fits
    _ ≤ √(∑ i, s i ^ 2) * √(∑ i, ‖C (v i)‖ ^ 2) := pairing_le_captured C u v s hu.norm_eq_one
    _ ≤ B * √((Fintype.card I : ℝ) * tau + ∑ j, ‖p j‖ ^ 2) := by
      have h := Real.sqrt_le_sqrt (captured_energy_bound C hv tau p envelope)
      exact mul_le_mul limit h (Real.sqrt_nonneg _) ((Real.sqrt_nonneg _).trans limit)

/-- An operator cap gives the cheap square-root-of-width necessary margin bound. -/
theorem margin_le_operator_cap {I J : Type*} [Fintype I]
    (T : Finset J) (weight baseline target : J → ℝ) (q : J → Q) (delta : J → K)
    (u : I → Q) (v : I → K) (s : I → ℝ)
    (hu : Orthonormal ℝ u) (hv : Orthonormal ℝ v) (B M : ℝ) (hM : 0 ≤ M)
    (limit : √(∑ i, s i ^ 2) ≤ B)
    (nonnegative : ∀ j ∈ T, 0 ≤ weight j)
    (fits : ∀ j ∈ T, target j ≤ baseline j + score u v s (q j) (delta j))
    (operator_cap : ∀ x, ‖witness T weight q delta x‖ ≤ M * ‖x‖) :
    surplus T weight baseline target ≤ B * (√(Fintype.card I : ℝ) * M) := by
  let p : Fin 0 → K := Fin.elim0
  have envelope (x : K) : ‖witness T weight q delta x‖ ^ 2 ≤
      M ^ 2 * ‖x‖ ^ 2 + ∑ j, ⟪p j, x⟫_ℝ ^ 2 := by
    rw [Fin.sum_univ_zero, add_zero, ← mul_pow]
    gcongr
    exact operator_cap x
  have h := margin_le_gram_envelope T weight baseline target q delta u v s hu hv B (M ^ 2) p
    limit nonnegative fits envelope
  simpa only [Fin.sum_univ_zero, add_zero, Real.sqrt_mul (Nat.cast_nonneg _), Real.sqrt_sq hM] using h

/-- A strict violation excludes every fitting orthogonal realization within the declared width. -/
theorem rank_budget_obstruction {I J L : Type*} [Fintype I] [Fintype L]
    (T : Finset J) (weight baseline target : J → ℝ) (q : J → Q) (delta : J → K)
    (u : I → Q) (v : I → K) (s : I → ℝ)
    (hu : Orthonormal ℝ u) (hv : Orthonormal ℝ v)
    (r : ℕ) (width : Fintype.card I ≤ r) (B tau : ℝ) (ht : 0 ≤ tau) (p : L → K)
    (limit : √(∑ i, s i ^ 2) ≤ B)
    (nonnegative : ∀ j ∈ T, 0 ≤ weight j)
    (envelope : ∀ x, ‖witness T weight q delta x‖ ^ 2 ≤ tau * ‖x‖ ^ 2 + ∑ j, ⟪p j, x⟫_ℝ ^ 2)
    (violates : B * √((r : ℝ) * tau + ∑ j, ‖p j‖ ^ 2) < surplus T weight baseline target) :
    ¬ (∀ j ∈ T, target j ≤ baseline j + score u v s (q j) (delta j)) := by
  intro fits
  have width' : (Fintype.card I : ℝ) ≤ (r : ℝ) := by exact_mod_cast width
  have en := mul_le_mul_of_nonneg_right width' ht
  have h := margin_le_gram_envelope T weight baseline target q delta u v s hu hv B tau p
    limit nonnegative fits envelope
  exact (not_lt_of_ge (h.trans (mul_le_mul_of_nonneg_left
    (Real.sqrt_le_sqrt (add_le_add_right en _)) ((Real.sqrt_nonneg _).trans limit)))) violates

/-- Clipping at a threshold between selected and unselected energies gives their exact top sum. -/
theorem clipping_threshold_exact {J : Type*} [Fintype J] (selected : Finset J)
    (energy : J → ℝ) (tau : ℝ)
    (top : ∀ j ∈ selected, tau ≤ energy j) (rest : ∀ j ∉ selected, energy j ≤ tau) :
    (selected.card : ℝ) * tau + ∑ j, max (energy j - tau) 0 = ∑ j ∈ selected, energy j := by
  classical
  have through : (∑ j ∈ selected, max (energy j - tau) 0) = ∑ j, max (energy j - tau) 0 :=
    Finset.sum_subset (Finset.subset_univ _) fun j _ out => by
      rw [max_eq_right (sub_nonpos.mpr (rest j out))]
  rw [← through]
  have h : (∑ j ∈ selected, max (energy j - tau) 0) = ∑ j ∈ selected, (energy j - tau) :=
    Finset.sum_congr rfl fun j hj => max_eq_left (sub_nonneg.mpr (top j hj))
  rw [h, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  ring

omit [InnerProductSpace ℝ Q] in
/-- An orthogonal quadratic spectral expansion supplies the Gram envelope after clipping. -/
theorem spectral_clipping_envelope {J : Type*} [Fintype J] (C : K → Q) (w : J → K)
    (hw : Orthonormal ℝ w) (energy : J → ℝ) (tau : ℝ) (ht : 0 ≤ tau)
    (expansion : ∀ x, ‖C x‖ ^ 2 = ∑ j, energy j * ⟪w j, x⟫_ℝ ^ 2) :
    let p : J → K := fun j => √(max (energy j - tau) 0) • w j
    (∀ x, ‖C x‖ ^ 2 ≤ tau * ‖x‖ ^ 2 + ∑ j, ⟪p j, x⟫_ℝ ^ 2) ∧
      (∑ j, ‖p j‖ ^ 2) = ∑ j, max (energy j - tau) 0 := by
  dsimp only
  have hroot (j : J) : (√(max (energy j - tau) 0)) ^ 2 = max (energy j - tau) 0 :=
    Real.sq_sqrt (le_max_right _ _)
  constructor
  · intro x
    simp_rw [real_inner_smul_left, mul_pow, hroot]
    rw [expansion x]
    calc
      _ ≤ ∑ j, (tau + max (energy j - tau) 0) * ⟪w j, x⟫_ℝ ^ 2 := by
        apply Finset.sum_le_sum
        intro j _
        have h := le_max_left (energy j - tau) 0
        exact mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _)
      _ = tau * (∑ j, ⟪w j, x⟫_ℝ ^ 2) + ∑ j, max (energy j - tau) 0 * ⟪w j, x⟫_ℝ ^ 2 := by
        simp only [add_mul, Finset.sum_add_distrib, Finset.mul_sum]
      _ ≤ _ := by
        apply add_le_add_right (mul_le_mul_of_nonneg_left _ ht)
        simpa only [real_inner_comm x _] using real_bessel hw x
  · apply Finset.sum_congr rfl
    intro j _
    rw [norm_smul, hw.norm_eq_one, mul_one, Real.norm_eq_abs, sq_abs, hroot]

/-- The sharp top-energy margin bound from a supplied exact singular-energy expansion. -/
theorem margin_le_top_spectral_energy {I J L : Type*} [Fintype I] [Fintype L]
    (T : Finset J) (weight baseline target : J → ℝ) (q : J → Q) (delta : J → K)
    (u : I → Q) (v : I → K) (s : I → ℝ) (hu : Orthonormal ℝ u) (hv : Orthonormal ℝ v)
    (B : ℝ) (limit : √(∑ i, s i ^ 2) ≤ B)
    (nonnegative : ∀ j ∈ T, 0 ≤ weight j)
    (fits : ∀ j ∈ T, target j ≤ baseline j + score u v s (q j) (delta j))
    (w : L → K) (hw : Orthonormal ℝ w) (energy : L → ℝ)
    (expansion : ∀ x, ‖witness T weight q delta x‖ ^ 2 = ∑ j, energy j * ⟪w j, x⟫_ℝ ^ 2)
    (selected : Finset L) (width : selected.card = Fintype.card I) (tau : ℝ) (ht : 0 ≤ tau)
    (top : ∀ j ∈ selected, tau ≤ energy j) (rest : ∀ j ∉ selected, energy j ≤ tau) :
    surplus T weight baseline target ≤ B * √(∑ j ∈ selected, energy j) := by
  let p : L → K := fun j => √(max (energy j - tau) 0) • w j
  have ⟨h1, h2⟩ := spectral_clipping_envelope (witness T weight q delta) w hw energy tau ht expansion
  have main := margin_le_gram_envelope T weight baseline target q delta u v s hu hv B tau p
    limit nonnegative fits h1
  have e := clipping_threshold_exact selected energy tau top rest
  change (∑ j, ‖p j‖ ^ 2) = _ at h2
  rw [h2, ← width, e] at main
  exact main

end KAM.LowRankMargin
