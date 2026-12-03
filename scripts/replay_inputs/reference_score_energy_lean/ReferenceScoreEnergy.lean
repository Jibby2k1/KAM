import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Sqrt
import Mathlib.LinearAlgebra.Matrix.Trace

namespace KAM.ReferenceScoreEnergy

open Matrix
open scoped BigOperators Matrix

section ProductGrid

variable {U V I J : Type*} [Fintype U] [Fintype V] [Fintype I] [Fintype J]

noncomputable def scores (Q : Matrix U I ℝ) (W : Matrix I J ℝ) (K : Matrix V J ℝ) :
    Matrix U V ℝ := Q * W * Kᵀ

noncomputable def energy (p : U → ℝ) (q : V → ℝ) (S : Matrix U V ℝ) : ℝ :=
  ∑ u, ∑ v, (p u * q v) * (S u v)^2

noncomputable def frobSq (S : Matrix U V ℝ) : ℝ := ∑ u, ∑ v, (S u v)^2

theorem frob_trace (S : Matrix U V ℝ) : frobSq S = trace (Sᵀ * S) := by
  unfold frobSq trace
  simp only [diag_apply, mul_apply, transpose_apply, ← pow_two]
  exact Finset.sum_comm

theorem gram_product_energy (Q : Matrix U I ℝ) (W : Matrix I J ℝ) (K : Matrix V J ℝ) :
    frobSq (scores Q W K) = trace (Wᵀ * (Qᵀ * Q) * W * (Kᵀ * K)) := by
  rw [frob_trace]
  simp only [scores, transpose_mul, transpose_transpose]
  rw [Matrix.mul_assoc K, trace_mul_comm K]
  simp only [Matrix.mul_assoc]

theorem product_energy_eq_weighted_frob [DecidableEq U] [DecidableEq V]
    (r : U → ℝ) (s : V → ℝ) (S : Matrix U V ℝ) :
    energy (fun u => (r u)^2) (fun v => (s v)^2) S =
      frobSq (diagonal r * S * diagonal s) := by
  unfold energy frobSq
  apply Finset.sum_congr rfl
  intro u _
  apply Finset.sum_congr rfl
  intro v _
  rw [mul_diagonal, diagonal_mul]
  ring

theorem weighted_product_moments [DecidableEq U] [DecidableEq V]
    (r : U → ℝ) (s : V → ℝ) (Q : Matrix U I ℝ) (W : Matrix I J ℝ) (K : Matrix V J ℝ) :
    let Qw := diagonal r * Q
    let Kw := diagonal s * K
    energy (fun u => (r u)^2) (fun v => (s v)^2) (scores Q W K) =
      trace (Wᵀ * (Qwᵀ * Qw) * W * (Kwᵀ * Kw)) := by
  dsimp
  rw [product_energy_eq_weighted_frob, ← gram_product_energy]
  simp only [scores, transpose_mul, diagonal_transpose, Matrix.mul_assoc]

omit [Fintype U] [Fintype V] in
theorem gauge_preserves_scores [DecidableEq I] [DecidableEq J]
    (Q : Matrix U I ℝ) (W : Matrix I J ℝ) (K : Matrix V J ℝ)
    (A Ai : Matrix I I ℝ) (B Bi : Matrix J J ℝ)
    (ha : A * Ai = 1) (hb : B * Bi = 1) :
    scores (Q * A) (Ai * W * Biᵀ) (K * B) = scores Q W K := by
  simp only [scores, transpose_mul]
  calc
    Q * A * (Ai * W * Biᵀ) * (Bᵀ * Kᵀ)
        = Q * ((A * Ai) * W) * ((Biᵀ * Bᵀ) * Kᵀ) := by simp only [Matrix.mul_assoc]
    _ = Q * W * Kᵀ := by simp [← transpose_mul, ha, hb]

theorem gauge_preserves_product_energy [DecidableEq I] [DecidableEq J]
    (p : U → ℝ) (q : V → ℝ) (Q : Matrix U I ℝ) (W : Matrix I J ℝ) (K : Matrix V J ℝ)
    (A Ai : Matrix I I ℝ) (B Bi : Matrix J J ℝ)
    (ha : A * Ai = 1) (hb : B * Bi = 1) :
    energy p q (scores (Q * A) (Ai * W * Biᵀ) (K * B)) = energy p q (scores Q W K) := by
  rw [gauge_preserves_scores Q W K A Ai B Bi ha hb]

theorem zero_energy_iff_support (p : U → ℝ) (q : V → ℝ) (S : Matrix U V ℝ)
    (hp : ∀ u, 0 ≤ p u) (hq : ∀ v, 0 ≤ q v) :
    energy p q S = 0 ↔ ∀ u v, 0 < p u → 0 < q v → S u v = 0 := by
  classical
  have hterm (u : U) (v : V) : 0 ≤ p u * q v * (S u v)^2 :=
    mul_nonneg (mul_nonneg (hp u) (hq v)) (sq_nonneg _)
  constructor
  · intro hz u v hu hv
    unfold energy at hz
    have hrow : (∑ v, p u * q v * (S u v)^2) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun u _ => Finset.sum_nonneg (fun v _ => hterm u v))).mp
        hz u (Finset.mem_univ u)
    have ht : p u * q v * (S u v)^2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun v _ => hterm u v)).mp hrow v (Finset.mem_univ v)
    have hsq := (mul_eq_zero.mp ht).resolve_left (mul_pos hu hv).ne'
    exact pow_eq_zero hsq
  · intro hs
    unfold energy
    apply Finset.sum_eq_zero
    intro u _
    apply Finset.sum_eq_zero
    intro v _
    rcases eq_or_lt_of_le (hp u) with hu | hu
    · simp [← hu]
    rcases eq_or_lt_of_le (hq v) with hv | hv
    · simp [← hv]
    simp [hs u v hu hv]

theorem score_grid_dual_pairing (Q : Matrix U I ℝ) (W : Matrix I J ℝ)
    (K : Matrix V J ℝ) (H : Matrix U V ℝ) :
    trace ((Qᵀ * H * K)ᵀ * W) = trace (Hᵀ * scores Q W K) := by
  simp only [scores, transpose_mul, transpose_transpose]
  rw [Matrix.mul_assoc Kᵀ, trace_mul_comm Kᵀ]
  simp only [Matrix.mul_assoc]

theorem zero_grid_iff_covered_block (Q : Matrix U I ℝ) (W : Matrix I J ℝ)
    (K : Matrix V J ℝ) (L : Matrix I U ℝ) (M : Matrix J V ℝ)
    (hQ : Q * (L * Q) = Q) (hK : K * (M * K) = K) :
    scores Q W K = 0 ↔ (L * Q) * W * (M * K)ᵀ = 0 := by
  constructor
  · intro h
    calc
      (L * Q) * W * (M * K)ᵀ = L * scores Q W K * Mᵀ := by
        simp only [scores, transpose_mul, Matrix.mul_assoc]
      _ = 0 := by rw [h, Matrix.mul_zero, Matrix.zero_mul]
  · intro h
    calc
      scores Q W K = Q * ((L * Q) * W * (M * K)ᵀ) * Kᵀ := by
        calc
          scores Q W K = (Q * (L * Q)) * W * (K * (M * K))ᵀ := by rw [hQ, hK]; rfl
          _ = _ := by simp only [transpose_mul, Matrix.mul_assoc]
      _ = 0 := by rw [h, Matrix.mul_zero, Matrix.zero_mul]

end ProductGrid

section SpectralCoordinates

variable {I T : Type*} [Fintype I] [Fintype T]

noncomputable def primalSq (s x : I → ℝ) : ℝ := ∑ i, (s i * x i)^2
noncomputable def dualSq (s c : I → ℝ) : ℝ := ∑ i, (c i / s i)^2
noncomputable def linearScore (c x : I → ℝ) : ℝ := ∑ i, c i * x i

theorem spectral_pairing (s c x : I → ℝ) (hcover : ∀ i, s i = 0 → c i = 0) :
    linearScore c x = ∑ i, (s i * x i) * (c i / s i) := by
  unfold linearScore
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : s i = 0
  · simp [h, hcover i h]
  · field_simp

theorem spectral_dual_sq_le (s c x : I → ℝ) (hcover : ∀ i, s i = 0 → c i = 0) :
    linearScore c x ^ 2 ≤ primalSq s x * dualSq s c := by
  rw [spectral_pairing s c x hcover]
  exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => s i * x i) (fun i => c i / s i)

theorem spectral_dual_bound (s c x : I → ℝ) (B : ℝ) (hB : 0 ≤ B)
    (hcover : ∀ i, s i = 0 → c i = 0) (hbudget : primalSq s x ≤ B^2) :
    |linearScore c x| ≤ B * Real.sqrt (dualSq s c) := by
  have hd : 0 ≤ dualSq s c := Finset.sum_nonneg (fun i _ => sq_nonneg (c i / s i))
  have hsq := (spectral_dual_sq_le s c x hcover).trans (mul_le_mul_of_nonneg_right hbudget hd)
  have hs : (B * Real.sqrt (dualSq s c))^2 = B^2 * dualSq s c := by
    rw [mul_pow, Real.sq_sqrt hd]
  rw [← hs, ← sq_abs (linearScore c x)] at hsq
  exact le_of_sq_le_sq hsq (mul_nonneg hB (Real.sqrt_nonneg _))

theorem spectral_zero_dual (s c x : I → ℝ) (hcover : ∀ i, s i = 0 → c i = 0)
    (hz : dualSq s c = 0) : linearScore c x = 0 := by
  have h := spectral_dual_sq_le s c x hcover
  rw [hz, mul_zero] at h
  exact pow_eq_zero (le_antisymm h (sq_nonneg _))

theorem spectral_dual_attained (s c : I → ℝ) (B : ℝ) (hD : 0 < dualSq s c) :
    ∃ x : I → ℝ, primalSq s x = B^2 ∧ linearScore c x = B * Real.sqrt (dualSq s c) := by
  let d := dualSq s c
  let z := Real.sqrt d
  have hz : z ≠ 0 := (Real.sqrt_pos.2 hD).ne'
  have hs : z^2 = d := Real.sq_sqrt hD.le
  let x : I → ℝ := fun i => (B / z) * (c i / s i) / s i
  have hx (i : I) : s i * x i = (B / z) * (c i / s i) := by
    dsimp only [x]
    by_cases hi : s i = 0
    · simp [hi]
    · field_simp
  have hcx (i : I) : c i * x i = (B / z) * (c i / s i)^2 := by
    dsimp only [x]
    by_cases hi : s i = 0
    · simp [hi]
    · field_simp
  refine ⟨x, ?_, ?_⟩
  · unfold primalSq
    simp only [hx, mul_pow, ← Finset.mul_sum]
    change (B / z)^2 * d = B^2
    rw [← hs]
    field_simp
  · unfold linearScore
    simp only [hcx, ← Finset.mul_sum]
    change (B / z) * d = B * z
    rw [← hs]
    field_simp

theorem spectral_uncovered_all_scores [DecidableEq I] (s c : I → ℝ)
    (j : I) (hs : s j = 0) (hc : c j ≠ 0) (a : ℝ) :
    ∃ x : I → ℝ, primalSq s x = 0 ∧ linearScore c x = a := by
  refine ⟨fun i => if i=j then a/c j else 0, ?_, ?_⟩
  · unfold primalSq
    apply Finset.sum_eq_zero
    intro i _
    by_cases hi : i = j
    · subst i
      simp [hs]
    · simp [hi]
  · unfold linearScore
    simp only [mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true]
    field_simp

noncomputable def aggregate (weight : T → ℝ) (atom : T → I → ℝ) : I → ℝ :=
  fun i => ∑ t, weight t * atom t i

theorem signed_margin_necessary (s x : I → ℝ) (atom : T → I → ℝ) (weight baseline floor : T → ℝ)
    (B : ℝ) (hB : 0 ≤ B) (hweight : ∀ t, 0 ≤ weight t)
    (hfit : ∀ t, floor t ≤ baseline t + linearScore (atom t) x)
    (hcover : ∀ i, s i = 0 → aggregate weight atom i = 0) (hbudget : primalSq s x ≤ B^2) :
    (∑ t, weight t * (floor t - baseline t)) ≤ B * Real.sqrt (dualSq s (aggregate weight atom)) := by
  have hp : (∑ t, weight t * (floor t - baseline t)) ≤ ∑ t, weight t * linearScore (atom t) x :=
    Finset.sum_le_sum fun t _ => mul_le_mul_of_nonneg_left (by linarith [hfit t]) (hweight t)
  have he : (∑ t, weight t * linearScore (atom t) x) = linearScore (aggregate weight atom) x := by
    unfold linearScore aggregate
    simp only [Finset.mul_sum, Finset.sum_mul, mul_assoc]
    exact Finset.sum_comm
  rw [he] at hp
  exact hp.trans ((le_abs_self _).trans (spectral_dual_bound s (aggregate weight atom) x B hB hcover hbudget))

end SpectralCoordinates

end KAM.ReferenceScoreEnergy
