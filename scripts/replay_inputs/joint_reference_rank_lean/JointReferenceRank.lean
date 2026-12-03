import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Sqrt
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped BigOperators
open Finset

namespace KAM.JointReferenceRank

variable {I : Type*} [Fintype I] [DecidableEq I]

def outer (x y : I → ℝ) : I → I → ℝ :=
  fun i j => x i * y j

def off (W : I → I → ℝ) (p : I × I) : ℝ :=
  if p.1 = p.2 then 0 else W p.1 p.2

def diagSum (W : I → I → ℝ) : ℝ :=
  ∑ i, W i i

def offSum (W : I → I → ℝ) : ℝ :=
  ∑ p : I × I, off W p

def diagSq (W : I → I → ℝ) : ℝ :=
  ∑ i, (W i i) ^ 2

def offSq (W : I → I → ℝ) : ℝ :=
  ∑ p : I × I, (off W p) ^ 2

def energy (L : ℝ) (W : I → I → ℝ) : ℝ :=
  diagSq W + L * offSq W

def margin (W : I → I → ℝ) : ℝ :=
  diagSum W + offSum W

theorem margin_eq_grid_sum (W : I → I → ℝ) :
    margin W = ∑ i, ∑ j, W i j := by
  rw [margin, diagSum, offSum, Fintype.sum_prod_type]
  unfold off
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  have h : ∀ j, W i j = (if i = j then W i i else 0) +
      (if i = j then 0 else W i j) := by
    intro j
    by_cases eq : i = j <;> simp_all
  conv_rhs => arg 2; ext j; rw [h j]
  rw [Finset.sum_add_distrib]
  simp

theorem squared_grid_eq (W : I → I → ℝ) :
    diagSq W + offSq W = ∑ i, ∑ j, (W i j)^2 := by
  let V : I → I → ℝ := fun i j => (W i j)^2
  have h := margin_eq_grid_sum V
  unfold margin diagSum offSum at h
  unfold diagSq offSq
  rw [← h]
  congr 1
  apply Finset.sum_congr rfl
  intro p _
  unfold off V
  split
  · norm_num
  · rfl

theorem rank_one_diag_squared_bound (x y : I → ℝ) :
    (diagSum (outer x y)) ^ 2 ≤ diagSq (outer x y) + offSq (outer x y) := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq (univ : Finset I) x y
  rw [squared_grid_eq]
  unfold diagSum outer
  calc
    (∑ i, x i * y i)^2 ≤ (∑ i, (x i)^2) * ∑ j, (y j)^2 := h
    _ = ∑ i, ∑ j, (x i * y j)^2 := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro i _
      rw [Finset.mul_sum]
      simp only [mul_pow]

theorem off_sum_squared_bound (W : I → I → ℝ) :
    (offSum W)^2 ≤ (Fintype.card I : ℝ)^2 * offSq W := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq (univ : Finset (I × I))
    (fun _ => (1 : ℝ)) (off W)
  simpa [offSum, offSq, Fintype.card_prod, pow_two] using h

theorem rank_one_joint_margin_bound (x y : I → ℝ) (L : ℝ) (hL : 1 < L) :
    (margin (outer x y))^2 ≤
      (1 + (Fintype.card I : ℝ)^2 / (L - 1)) * energy L (outer x y) := by
  let W := outer x y
  have hD := rank_one_diag_squared_bound x y
  have hO := off_sum_squared_bound W
  have hP : 0 < L - 1 := sub_pos.mpr hL
  have hC : (diagSum W + offSum W)^2 ≤
      (1 + (Fintype.card I : ℝ)^2 / (L - 1)) *
        (diagSum W ^ 2 + (L - 1) * offSq W) := by
    let n := (Fintype.card I : ℝ)
    have hOffNonneg : 0 ≤ offSq W := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
    let a := Real.sqrt (offSq W)
    have ha : a^2 = offSq W := Real.sq_sqrt hOffNonneg
    have ha0 : 0 ≤ a := Real.sqrt_nonneg _
    have hn0 : 0 ≤ n := Nat.cast_nonneg _
    have habs : |offSum W| ≤ n * a := by
      have hsq : |offSum W|^2 ≤ (n * a)^2 := by
        rw [sq_abs, mul_pow, ha]
        exact hO
      exact le_of_sq_le_sq hsq (mul_nonneg hn0 ha0)
    have hsumAbs : |diagSum W + offSum W| ≤ |diagSum W| + n * a :=
      (abs_add_le _ _).trans (add_le_add_left habs _)
    have hpoint : (diagSum W + offSum W)^2 ≤ (|diagSum W| + n * a)^2 := by
      rw [← sq_abs (diagSum W + offSum W)]
      exact pow_le_pow_left₀ (abs_nonneg _) hsumAbs 2
    have htwo : (|diagSum W| + n * a)^2 ≤
        (1 + n^2 / (L - 1)) * (diagSum W^2 + (L - 1) * offSq W) := by
      rw [← sq_abs (diagSum W), ← ha]
      have hsq := sq_nonneg (n * |diagSum W| - (L - 1) * a)
      have hr : (1 + n^2 / (L - 1)) * (|diagSum W|^2 + (L - 1)*a^2) =
          ((L - 1 + n^2) * (|diagSum W|^2 + (L - 1)*a^2)) / (L - 1) := by
        field_simp [hP.ne']
      rw [hr]
      apply (le_div_iff₀ hP).2
      nlinarith only [hsq]
    exact hpoint.trans htwo
  change (diagSum W + offSum W)^2 ≤ _ * (diagSq W + L * offSq W)
  apply hC.trans
  apply mul_le_mul_of_nonneg_left
  · change (diagSum W)^2 + (L - 1) * offSq W ≤ _
    linarith
  · positivity

def constantDiagonal (t : ℝ) : I → I → ℝ :=
  fun i j => if i = j then t else 0

omit [Fintype I] in
theorem constant_diagonal_has_zero_off (t : ℝ) (p : I × I) :
    off (constantDiagonal t) p = 0 := by
  unfold off constantDiagonal
  split <;> simp_all

theorem constant_diagonal_margin_energy (t L : ℝ) :
    margin (constantDiagonal (I := I) t) = Fintype.card I * t ∧
    energy L (constantDiagonal (I := I) t) = Fintype.card I * t^2 := by
  simp [margin, energy, diagSum, diagSq, offSum, offSq,
    constant_diagonal_has_zero_off, constantDiagonal, nsmul_eq_mul]

theorem product_grid_bound_and_attainment (n : ℕ) (hn : 0 < n) :
    (∀ W : Fin n → Fin n → ℝ, energy 1 W ≤ 1 → (margin W)^2 ≤ n^2) ∧
    ∃ x y : Fin n → ℝ, energy 1 (outer x y) = 1 ∧ margin (outer x y) = n := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  constructor
  · intro W hW
    have h := Finset.sum_mul_sq_le_sq_mul_sq (univ : Finset (Fin n × Fin n))
        (fun _ => (1 : ℝ)) (fun p => W p.1 p.2)
    simp [Fintype.card_prod, Fintype.sum_prod_type, ← squared_grid_eq, ← margin_eq_grid_sum,
      nsmul_eq_mul, ← pow_two] at h
    rw [energy, one_mul] at hW
    exact h.trans (by nlinarith only [mul_le_mul_of_nonneg_left hW (sq_nonneg (n : ℝ))])
  · refine ⟨fun _ => (n : ℝ)⁻¹, fun _ => 1, ?_, ?_⟩
    · rw [energy, one_mul, squared_grid_eq]
      simp [outer, nsmul_eq_mul]
      field_simp [hn0]
    · rw [margin_eq_grid_sum]
      simp [outer, nsmul_eq_mul, hn0]

theorem exact_joint_rank_gap :
    (∀ x y : Fin 4 → ℝ, energy 257 (outer x y) ≤ 1 → (margin (outer x y))^2 ≤ 17/16) ∧
    ∃ W : Fin 4 → Fin 4 → ℝ, energy 257 W = 1 ∧ margin W = 2 := by
  constructor
  · intro x y hW
    have h := rank_one_joint_margin_bound x y 257 (by norm_num)
    norm_num at h
    exact h.trans (by nlinarith only [hW])
  · have h := constant_diagonal_margin_energy (I := Fin 4) (1/2) 257
    norm_num at h
    exact ⟨constantDiagonal (1/2), h.2, h.1⟩

end KAM.JointReferenceRank
