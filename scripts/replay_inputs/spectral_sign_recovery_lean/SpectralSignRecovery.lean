import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Fin

namespace KAM.SpectralSignRecovery

open scoped BigOperators

variable {I : Type*} [Fintype I]

def energy (A : I → I → ℝ) (x : I → ℝ) : ℝ :=
  ∑ i, ∑ j, A i j * (x i * x j)

theorem abs_preserves_squared_norm (x : I → ℝ) :
    (∑ i, |x i| ^ 2) = ∑ i, x i ^ 2 := by
  exact Finset.sum_congr rfl (fun i _ => sq_abs (x i))

theorem nonnegative_energy_abs (A : I → I → ℝ) (x : I → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) : energy A x ≤ energy A (fun i => |x i|) := by
  unfold energy
  apply Finset.sum_le_sum
  intro i _
  apply Finset.sum_le_sum
  intro j _
  rw [← abs_mul]
  exact mul_le_mul_of_nonneg_left (le_abs_self _) (hA i j)

theorem mixed_sign_strictly_improves (A : I → I → ℝ) (x : I → ℝ)
    (hA : ∀ i j, 0 < A i j) (p q : I) (hp : 0 < x p) (hq : x q < 0) :
    energy A x < energy A (fun i => |x i|) := by
  have component (i j : I) : A i j * (x i * x j) ≤ A i j * (|x i| * |x j|) := by
    rw [← abs_mul]
    exact mul_le_mul_of_nonneg_left (le_abs_self _) (le_of_lt (hA i j))
  unfold energy
  apply Finset.sum_lt_sum
  · intro i _
    exact Finset.sum_le_sum (fun j _ => component i j)
  · refine ⟨p, Finset.mem_univ _, Finset.sum_lt_sum (fun j _ => component p j) ?_⟩
    refine ⟨q, Finset.mem_univ _, ?_⟩
    rw [← abs_mul]
    apply mul_lt_mul_of_pos_left _ (hA p q)
    have negative : x p * x q < 0 := mul_neg_of_pos_of_neg hp hq
    rw [abs_of_neg negative]
    exact lt_trans negative (neg_pos.mpr negative)

theorem maximizer_has_weakly_common_sign (A : I → I → ℝ) (x : I → ℝ)
    (hA : ∀ i j, 0 < A i j) (maximal : energy A (fun i => |x i|) ≤ energy A x) :
    (∀ i, 0 ≤ x i) ∨ (∀ i, x i ≤ 0) := by
  by_cases h : ∃ q, x q < 0
  · obtain ⟨q, hq⟩ := h
    right
    intro p
    by_contra hp
    exact (not_lt_of_ge maximal) (mixed_sign_strictly_improves A x hA p q (lt_of_not_ge hp) hq)
  · left
    intro i
    exact le_of_not_gt (fun hi => h ⟨i, hi⟩)

theorem nonnegative_eigenstate_strictly_positive (A : I → I → ℝ) (x : I → ℝ) (lam : ℝ)
    (hA : ∀ i j, 0 < A i j) (positive_lam : 0 < lam) (hx : ∀ i, 0 ≤ x i)
    (some_pos : ∃ i, 0 < x i) (eig : ∀ i, (∑ j, A i j * x j) = lam * x i) : ∀ i, 0 < x i := by
  intro i
  obtain ⟨j, hj⟩ := some_pos
  have total : 0 < ∑ j, A i j * x j :=
    Finset.sum_pos' (fun k _ => mul_nonneg (le_of_lt (hA i k)) (hx k))
      ⟨j, Finset.mem_univ _, mul_pos (hA i j) hj⟩
  rw [eig i] at total
  by_contra h
  exact (not_lt_of_ge (mul_nonpos_of_nonneg_of_nonpos (le_of_lt positive_lam) (le_of_not_gt h))) total

theorem maximizing_eigenstate_has_strict_common_sign (A : I → I → ℝ) (x : I → ℝ) (lam : ℝ)
    (hA : ∀ i j, 0 < A i j) (positive_lam : 0 < lam) (nonzero : ∃ i, x i ≠ 0)
    (maximal : energy A (fun i => |x i|) ≤ energy A x) (eig : ∀ i, (∑ j, A i j * x j) = lam * x i) :
    (∀ i, 0 < x i) ∨ (∀ i, x i < 0) := by
  obtain ⟨i, hi⟩ := nonzero
  rcases maximizer_has_weakly_common_sign A x hA maximal with h | h
  · left
    exact nonnegative_eigenstate_strictly_positive A x lam hA positive_lam h
      ⟨i, lt_of_le_of_ne (h i) (Ne.symm hi)⟩ eig
  · right
    have negative_eig (k : I) : (∑ j, A k j * (-x j)) = lam * (-x k) := by
      rw [mul_neg]
      simp_rw [mul_neg, Finset.sum_neg_distrib, eig k]
    have negative_pos := nonnegative_eigenstate_strictly_positive A (fun i => -x i) lam hA positive_lam
      (fun j => neg_nonneg.mpr (h j)) ⟨i, neg_pos.mpr (lt_of_le_of_ne (h i) hi)⟩ negative_eig
    exact fun j => neg_pos.mp (negative_pos j)

theorem right_orientation_from_positive_column {J : Type*} (M : I → J → ℝ)
    (u : I → ℝ) (v : J → ℝ) (σ : ℝ) (hσ : 0 < σ) (hu : ∀ i, 0 < u i)
    (right : ∀ j, (∑ i, M i j * u i) = σ * v j)
    (vSign : (∀ j, 0 < v j) ∨ (∀ j, v j < 0)) (j : J)
    (col : ∀ i, 0 ≤ M i j) (colPos : ∃ i, 0 < M i j) : ∀ j, 0 < v j := by
  rcases vSign with pos | neg
  · exact pos
  · obtain ⟨i, hi⟩ := colPos
    have h : 0 < ∑ i, M i j * u i := Finset.sum_pos' (fun k _ => mul_nonneg (col k) (le_of_lt (hu k)))
      ⟨i, Finset.mem_univ _, mul_pos hi (hu i)⟩
    rw [right j] at h
    exact False.elim ((not_lt_of_ge (le_of_lt (mul_neg_of_pos_of_neg hσ (neg j)))) h)

end KAM.SpectralSignRecovery
