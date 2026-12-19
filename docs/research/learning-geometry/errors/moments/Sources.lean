import Heterogeneity

noncomputable section
namespace Moments
open Finset
variable {X F I S Ω : Type} [Fintype X] [Fintype F] [Fintype I] [Fintype Ω]
variable (R : Law Ω) (P : S → Law X) (draw : Ω → I → X) (s : I → S)

def sourceProducts : Prop :=
  ∀ i j, s i ≠ s j → ∀ g : X → X → ℝ,
    ∑ o, R.p o * g (draw o i) (draw o j) = between (P (s i)) (P (s j)) g

variable [DecidableEq S]
variable (w : I → ℝ) (r : X → ℝ) (φ : X → F → ℝ)

def sourceMoment (i : I) (f : F) := moment (P (s i)).p r φ f

omit [Fintype I] in
theorem one_source_pair (h : sourceProducts R P draw s) (i j : I) :
    (∑ o, R.p o * (if s i = s j then 0 else
      w i * w j * r (draw o i) * r (draw o j) * kernel (φ ∘ draw o) i j)) =
    (if s i = s j then 0 else
      w i * w j * 1 * 1 * kernel (sourceMoment P s r φ) i j) := by
  by_cases hij : s i = s j
  · simp [hij]
  simp only [if_neg hij, mul_one]
  have hpair : kernel (sourceMoment P s r φ) i j =
      ∑ o, R.p o * score r φ (draw o i) (draw o j) := by
    rw [h i j hij, between_dot]
    rfl
  rw [hpair, mul_sum]
  apply sum_congr rfl
  intro o _
  simp only [score, kernel, Function.comp_apply]
  ring

theorem expected_sources (h : sourceProducts R P draw s) :
    (∑ o, R.p o * cross s w (r ∘ draw o) (φ ∘ draw o)) =
    cross s w (fun _ => 1) (sourceMoment P s r φ) := by
  simp only [cross, mul_sum, Function.comp_apply]
  rw [sum_comm (s := (univ : Finset Ω)) (t := (univ : Finset I))]
  apply sum_congr rfl
  intro i _
  rw [sum_comm (s := (univ : Finset Ω)) (t := (univ : Finset I))]
  exact sum_congr rfl fun j _ => one_source_pair R P draw s w r φ h i j

theorem estimate_sources (h : sourceProducts R P draw s) :
    (∑ o, R.p o * estimate s w (r ∘ draw o) (φ ∘ draw o)) =
    estimate s w (fun _ => 1) (sourceMoment P s r φ) := by
  simp only [estimate, div_eq_mul_inv, ← mul_assoc, ← sum_mul]
  rw [expected_sources R P draw s w r φ h]

theorem common_moments (h : sourceProducts R P draw s) (hd : 0 < denominator s w)
    (m : F → ℝ) (hm : ∀ i f, sourceMoment P s r φ i f = m f) :
    (∑ o, R.p o * estimate s w (r ∘ draw o) (φ ∘ draw o)) = ∑ f, m f ^ 2 := by
  rw [estimate_sources R P draw s w r φ h, estimate, div_eq_iff hd.ne', mul_comm]
  simp only [cross, denominator, sum_mul, mul_one, kernel, hm, sq]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro j _
  split <;> simp

#print axioms one_source_pair
#print axioms expected_sources
#print axioms estimate_sources
#print axioms common_moments

end Moments
