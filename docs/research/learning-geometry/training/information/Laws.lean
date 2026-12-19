import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Predict
open Real Finset
variable {I : Type} [Fintype I]

structure Law (I : Type) [Fintype I] where
  p : I → ℝ
  pos : ∀ i, 0 < p i
  mass : ∑ i, p i = 1

theorem law_ext {P Q : Law I} (h : ∀ i, P.p i = Q.p i) : P = Q := by
  cases P
  cases Q
  simp only [Law.mk.injEq]
  exact funext h

def value (R P : Law I) := ∑ i, R.p i * log (P.p i)
def kl (R P : Law I) := ∑ i, R.p i * (log (R.p i) - log (P.p i))

theorem score_gap (R P : Law I) : value R R - value R P = kl R P := by
  simp only [value, kl, mul_sub, sum_sub_distrib]

def slack (R P : Law I) (i : I) := R.p i *
  (P.p i / R.p i - 1 - log (P.p i / R.p i))

theorem slack_nonnegative (R P : Law I) (i : I) : 0 ≤ slack R P i :=
  mul_nonneg (R.pos i).le (sub_nonneg.mpr
    (log_le_sub_one_of_pos (div_pos (P.pos i) (R.pos i))))

theorem sum_slack (R P : Law I) : ∑ i, slack R P i = kl R P := by
  have term (i : I) : slack R P i =
      P.p i - R.p i + R.p i * (log (R.p i) - log (P.p i)) := by
    rw [slack, log_div (P.pos i).ne' (R.pos i).ne', mul_sub, mul_sub,
      mul_div_cancel₀ _ (R.pos i).ne']
    ring
  simp only [term, sum_add_distrib, sum_sub_distrib, P.mass, R.mass, sub_self,
    zero_add, kl]

theorem kl_nonnegative (R P : Law I) : 0 ≤ kl R P := by
  rw [← sum_slack]
  exact sum_nonneg fun i _ => slack_nonnegative R P i

theorem kl_zero (R P : Law I) : kl R P = 0 ↔ P = R := by
  constructor
  · intro h
    rw [← sum_slack, sum_eq_zero_iff_of_nonneg (fun i _ => slack_nonnegative R P i)] at h
    apply law_ext
    intro i
    by_contra hn
    have h1 : P.p i / R.p i ≠ 1 := fun he => hn ((div_eq_one_iff_eq (R.pos i).ne').mp he)
    have hp : 0 < slack R P i := mul_pos (R.pos i) (sub_pos.mpr
      (log_lt_sub_one_of_pos (div_pos (P.pos i) (R.pos i)) h1))
    exact hp.ne' (h i (mem_univ i))
  · rintro rfl
    simp [kl]


structure Mass (E : Type) [Fintype E] where
  w : E → ℝ
  nonneg : ∀ e, 0 ≤ w e
  mass : ∑ e, w e = 1

variable {E : Type} [Fintype E]

theorem some_positive (W : Mass E) : ∃ e, 0 < W.w e := by
  by_contra! h
  have zero : ∑ e, W.w e = 0 :=
    sum_eq_zero (fun e _ => le_antisymm (h e) (W.nonneg e))
  exact one_ne_zero (W.mass.symm.trans zero)

/-- The true answer law with the evidence hidden, at one fixed state. -/
def mixture (W : Mass E) (R : E → Law I) : Law I where
  p i := ∑ e, W.w e * (R e).p i
  pos i := by
    obtain ⟨e,h⟩ := some_positive W
    exact sum_pos' (fun j _ => mul_nonneg (W.nonneg j) ((R j).pos i).le)
      ⟨e, mem_univ _, mul_pos h ((R e).pos i)⟩
  mass := by
    rw [sum_comm]
    simp only [← mul_sum, Law.mass, mul_one, W.mass]

theorem mix_score (W : Mass E) (R : E → Law I) (P : Law I) :
    value (mixture W R) P = ∑ e, W.w e * value (R e) P := by
  simp only [value, mixture, sum_mul, mul_sum, mul_assoc]
  rw [sum_comm]

#print axioms law_ext
#print axioms score_gap
#print axioms slack_nonnegative
#print axioms sum_slack
#print axioms kl_nonnegative
#print axioms kl_zero
#print axioms some_positive
#print axioms mix_score

end Predict
