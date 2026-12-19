import Population

noncomputable section
namespace Moments
open Finset
variable {X F I S Ω : Type} [Fintype X] [Fintype F] [Fintype I] [Fintype Ω]
variable (R : Law Ω) (P : Law X) (draw : Ω → I → X) (s : I → S)

/-- The law of each retained pair is the common product law, specified on every test. -/
def freshAcross : Prop :=
  ∀ i j, s i ≠ s j → ∀ g : X → X → ℝ,
    ∑ o, R.p o * g (draw o i) (draw o j) = independent P g

variable [DecidableEq S]
variable (w : I → ℝ) (r : X → ℝ) (φ : X → F → ℝ)

omit [Fintype I] in
theorem one_pair (h : freshAcross R P draw s) (i j : I) :
    (∑ o, R.p o * (if s i = s j then 0 else
      w i * w j * r (draw o i) * r (draw o j) * kernel (φ ∘ draw o) i j)) =
    (if s i = s j then 0 else w i * w j) * independent P (score r φ) := by
  by_cases hij : s i = s j
  · simp [hij]
  simp only [if_neg hij]
  rw [← h i j hij, mul_sum]
  apply sum_congr rfl
  intro o _
  simp only [score, kernel, Function.comp_apply]
  ring

theorem expected_cross (h : freshAcross R P draw s) :
    (∑ o, R.p o * cross s w (r ∘ draw o) (φ ∘ draw o)) =
    denominator s w * independent P (score r φ) := by
  simp only [cross, denominator, sum_mul, mul_sum, Function.comp_apply]
  rw [sum_comm (s := (univ : Finset Ω)) (t := (univ : Finset I))]
  apply sum_congr rfl
  intro i _
  rw [sum_comm (s := (univ : Finset Ω)) (t := (univ : Finset I))]
  exact sum_congr rfl fun j _ => one_pair R P draw s w r φ h i j

/-- No hypothesis concerns dependence within a source. Weights and source IDs are fixed. -/
theorem expected_estimate (h : freshAcross R P draw s) (hd : 0 < denominator s w) :
    (∑ o, R.p o * estimate s w (r ∘ draw o) (φ ∘ draw o)) =
    ∑ f, moment P.p r φ f ^ 2 := by
  simp only [estimate, div_eq_mul_inv, ← mul_assoc, ← sum_mul]
  rw [expected_cross R P draw s w r φ h, fresh_pair, mul_comm (denominator s w), mul_assoc, mul_inv_cancel₀ hd.ne', mul_one]

#print axioms one_pair
#print axioms expected_cross
#print axioms expected_estimate

end Moments
