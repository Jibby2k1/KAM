import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Data.Finset.Prod

noncomputable section
namespace Moments
open Finset
variable {I F S : Type} [Fintype I] [Fintype F]

def kernel (φ : I → F → ℝ) (i j : I) := ∑ f, φ i f * φ j f
def moment (w r : I → ℝ) (φ : I → F → ℝ) (f : F) := ∑ i, w i * r i * φ i f
def quadratic (w r : I → ℝ) (φ : I → F → ℝ) :=
  ∑ i, ∑ j, w i * w j * r i * r j * kernel φ i j

theorem gram_square (w r : I → ℝ) (φ : I → F → ℝ) :
    quadratic w r φ = ∑ f, moment w r φ f ^ 2 := by
  simp only [quadratic, kernel, moment, sq, sum_mul, mul_sum]
  rw [sum_comm (s := (univ : Finset F)) (t := (univ : Finset I))]
  apply sum_congr rfl
  intro i _
  rw [sum_comm (s := (univ : Finset F)) (t := (univ : Finset I))]
  apply sum_congr rfl
  intro j _
  apply sum_congr rfl
  intro f _
  ring

theorem gram_nonnegative (w r : I → ℝ) (φ : I → F → ℝ) :
    0 ≤ quadratic w r φ := by
  rw [gram_square]
  exact sum_nonneg fun _ _ => sq_nonneg _

theorem gram_zero (w r : I → ℝ) (φ : I → F → ℝ) :
    quadratic w r φ = 0 ↔ ∀ f, moment w r φ f = 0 := by
  rw [gram_square, sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)]
  simp

variable [DecidableEq S]

def restrict (s : I → S) (w : I → ℝ) (c : S) (i : I) :=
  if s i = c then w i else 0

def cross (s : I → S) (w r : I → ℝ) (φ : I → F → ℝ) :=
  ∑ i, ∑ j, if s i = s j then 0 else w i * w j * r i * r j * kernel φ i j

variable [Fintype S]

omit [Fintype I] in
theorem same_source (s : I → S) (w : I → ℝ) (i j : I) (u : ℝ) :
    (∑ c, restrict s w c i * restrict s w c j * u) =
      if s i = s j then w i * w j * u else 0 := by
  simp only [restrict, ite_mul, zero_mul]
  by_cases h : s i = s j
  · simp [h]
  · simp [h, Ne.symm h]

theorem remove_within (s : I → S) (w r : I → ℝ) (φ : I → F → ℝ) :
    cross s w r φ = quadratic w r φ - ∑ c, quadratic (restrict s w c) r φ := by
  unfold cross quadratic
  rw [sum_comm (s := (univ : Finset S)) (t := (univ : Finset I)), ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  rw [sum_comm (s := (univ : Finset S)) (t := (univ : Finset I)), ← sum_sub_distrib]
  apply sum_congr rfl
  intro j _
  have h := same_source s w i j (r i * r j * kernel φ i j)
  simp only [← mul_assoc] at h
  rw [h]
  split <;> simp

theorem blocked_identity (s : I → S) (w r : I → ℝ) (φ : I → F → ℝ) :
    cross s w r φ = ∑ f, (moment w r φ f ^ 2 -
      ∑ c, moment (restrict s w c) r φ f ^ 2) := by
  simp only [remove_within, gram_square]
  rw [sum_comm (s := (univ : Finset S)) (t := (univ : Finset F)), sum_sub_distrib]

theorem cross_le_full (s : I → S) (w r : I → ℝ) (φ : I → F → ℝ) :
    cross s w r φ ≤ quadratic w r φ := by
  rw [remove_within]
  exact sub_le_self _ (sum_nonneg fun _ _ => gram_nonnegative _ _ _)

#print axioms gram_square
#print axioms gram_nonnegative
#print axioms gram_zero
#print axioms same_source
#print axioms remove_within
#print axioms blocked_identity
#print axioms cross_le_full

end Moments
