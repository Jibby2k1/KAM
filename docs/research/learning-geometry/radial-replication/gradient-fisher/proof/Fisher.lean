import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

import Mathlib.Analysis.SpecialFunctions.Log.Basic

noncomputable section
namespace Fisher

variable {I : Type*} [Fintype I]
abbrev Vec (I : Type*) := I → ℝ
def Z (x : Vec I) := ∑ i, Real.exp (x i)
def prob (x : Vec I) : Vec I := fun i => Real.exp (x i) / Z x
def KL (p q : Vec I) := ∑ i, p i * Real.log (p i / q i)
def mean (p d : Vec I) := ∑ i, p i * d i
def halfVar (p d : Vec I) := (∑ i, p i * (d i - mean p d)^2) / 2

section Softmax
variable [Nonempty I]

theorem Zpos (x : Vec I) : 0 < Z x :=
  Finset.sum_pos (fun i _ => Real.exp_pos (x i)) Finset.univ_nonempty

theorem positive (x : Vec I) (i : I) : 0 < prob x i :=
  div_pos (Real.exp_pos _) (Zpos x)

theorem total (x : Vec I) : ∑ i, prob x i = 1 := by
  simp only [prob, div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ (Zpos x).ne'

theorem log_prob (x : Vec I) (i : I) :
    Real.log (prob x i) = x i - Real.log (Z x) := by
  rw [prob, Real.log_div (Real.exp_pos _).ne' (Zpos x).ne', Real.log_exp]

theorem loss (x y : Vec I) (i : I) :
    -Real.log (prob y i) - (-Real.log (prob x i)) =
      Real.log (Z y) - Real.log (Z x) - (y i - x i) := by
  rw [log_prob, log_prob]
  ring

theorem forward_KL (x y : Vec I) :
    KL (prob x) (prob y) =
      mean (prob x) (x-y) - (Real.log (Z x) - Real.log (Z y)) := by
  have h (i : I) : Real.log (prob x i / prob y i) =
      (x i - y i) - (Real.log (Z x) - Real.log (Z y)) := by
    rw [Real.log_div (positive x i).ne' (positive y i).ne', log_prob, log_prob]
    ring
  simp only [KL, h, mean, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib,
    ← Finset.sum_mul, total, one_mul]

theorem symmetric (x y : Vec I) :
    (KL (prob y) (prob x) + KL (prob x) (prob y)) / 2 =
      (∑ i, (prob y i - prob x i) * (y i - x i)) / 2 := by
  rw [forward_KL, forward_KL]
  simp only [mean, Pi.sub_apply, sub_mul, mul_sub, Finset.sum_sub_distrib]
  ring
end Softmax

theorem moments (p d : Vec I) (hp : ∑ i, p i = 1) :
    halfVar p d = ((∑ i, p i * d i ^ 2) - (mean p d)^2) / 2 := by
  have h (i : I) : p i * (d i - mean p d)^2 =
      p i*d i^2 - 2*(p i*d i)*mean p d + p i*(mean p d)^2 := by ring
  simp only [halfVar, h, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.sum_mul, ← Finset.mul_sum, hp]
  unfold mean
  ring

theorem pairwise (p d : Vec I) (hp : ∑ i, p i = 1) :
    halfVar p d = (∑ i, ∑ j, p i * p j * (d i - d j)^2) / 4 := by
  have h (i j : I) : p i * p j * (d i - d j)^2 =
      (p i*d i^2)*p j + p i*(p j*d j^2) - 2*(p i*d i)*(p j*d j) := by ring
  rw [moments p d hp]
  simp only [h, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum, ← Finset.sum_mul, hp, mean]
  ring

theorem shift (p d : Vec I) (c : ℝ) (hp : ∑ i, p i = 1) :
    halfVar p (fun i => d i + c) = halfVar p d := by
  rw [pairwise _ _ hp, pairwise _ _ hp]
  simp

theorem nullspace (p d : Vec I) (hp : ∑ i, p i = 1) (pos : ∀ i, 0 < p i) :
    halfVar p d = 0 ↔ ∃ c : ℝ, ∀ i, d i = c := by
  constructor
  · intro hv
    have hz : ∑ i, p i * (d i - mean p d)^2 = 0 := by
      rw [halfVar] at hv
      linarith
    refine ⟨mean p d, fun i => ?_⟩
    have nn (j : I) (_ : j ∈ Finset.univ) : 0 ≤ p j * (d j - mean p d)^2 :=
      mul_nonneg (pos j).le (sq_nonneg _)
    have h := (Finset.sum_eq_zero_iff_of_nonneg nn).mp hz i (Finset.mem_univ i)
    simpa [(pos i).ne', sub_eq_zero] using h
  · rintro ⟨c,h⟩
    rw [pairwise p d hp]
    simp [h]

#print axioms nullspace
#print axioms Zpos
#print axioms positive
#print axioms total
#print axioms log_prob
#print axioms loss
#print axioms forward_KL
#print axioms symmetric
#print axioms moments
#print axioms pairwise
#print axioms shift
end Fisher
