import Bernoulli

noncomputable section
namespace Frozen
open Finset
variable {I F : Type} [Fintype I] [Fintype F]

def linear (φ : I → F → ℝ) (a : F → ℝ) (i : I) := ∑ f, a f * φ i f

def score (w t q : I → ℝ) (φ : I → F → ℝ) (f : F) :=
  ∑ i, w i * (q i - t i) * φ i f

def stationary (w t q : I → ℝ) (φ : I → F → ℝ) : Prop :=
  ∀ f, score w t q φ f = 0

def correction (w t q : I → ℝ) (φ : I → F → ℝ) (a b : F → ℝ) :=
  ∑ f, (b f - a f) * score w t q φ f

theorem score_expansion (w t q : I → ℝ) (φ : I → F → ℝ) (a b : F → ℝ) :
    correction w t q φ a b =
      ∑ i, w i * (q i - t i) * (linear φ b i - linear φ a i) := by
  simp only [correction, score, linear, ← sum_sub_distrib, mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro f _
  ring

theorem correction_zero {w t q : I → ℝ} {φ : I → F → ℝ}
    (h : stationary w t q φ) (a b : F → ℝ) : correction w t q φ a b = 0 := by
  unfold stationary at h
  simp [correction, h]

theorem correction_bound {w t q : I → ℝ} {φ : I → F → ℝ} {ε : ℝ}
    (h : ∀ f, |score w t q φ f| ≤ ε) (a b : F → ℝ) :
    |correction w t q φ a b| ≤ ε * ∑ f, |b f - a f| := by
  unfold correction
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rw [mul_sum]
  apply sum_le_sum
  intro f _
  rw [abs_mul, mul_comm ε]
  exact mul_le_mul_of_nonneg_left (h f) (abs_nonneg _)

def energy (A : ℝ → ℝ) (w t z : I → ℝ) :=
  ∑ i, w i * (A (z i) - t i * z i)

theorem potential_identity (A : ℝ → ℝ) (w t q : I → ℝ)
    (φ : I → F → ℝ) (a b : F → ℝ) :
    energy A w t (linear φ b) - energy A w t (linear φ a) =
    (energy A w q (linear φ b) - energy A w q (linear φ a)) + correction w t q φ a b := by
  rw [score_expansion]
  simp only [energy, ← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  ring

def squared (w t z : I → ℝ) := ∑ i, w i * (t i - z i) ^ 2

theorem squared_projection (w t : I → ℝ) (φ : I → F → ℝ) (a b : F → ℝ)
    (h : stationary w t (linear φ a) φ) :
    squared w t (linear φ b) = squared w t (linear φ a) +
      squared w (linear φ a) (linear φ b) := by
  have hz := correction_zero h a b
  rw [score_expansion] at hz
  calc
    _ = squared w t (linear φ a) + squared w (linear φ a) (linear φ b) +
        2 * ∑ i, w i * (linear φ a i - t i) * (linear φ b i - linear φ a i) := by
      simp only [squared, mul_sum, ← sum_add_distrib]
      apply sum_congr rfl
      intro i _
      ring
    _ = _ := by rw [hz, mul_zero, add_zero]

#print axioms score_expansion
#print axioms correction_zero
#print axioms correction_bound
#print axioms potential_identity
#print axioms squared_projection

end Frozen
