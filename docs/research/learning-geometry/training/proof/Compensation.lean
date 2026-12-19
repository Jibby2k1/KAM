import Interaction
noncomputable section
namespace Vote
open Real Finset
variable {I : Type} [Fintype I]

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

theorem optimal (R P : Law I) : value R P ≤ value R R := by
  rw [← sub_nonneg, score_gap]
  exact kl_nonnegative R P

theorem optimal_iff (R P : Law I) : value R P = value R R ↔ P = R := by
  rw [eq_comm, ← sub_eq_zero, score_gap, kl_zero]

variable [Nonempty I]
def compensate (R : Law I) (d : I → ℝ) := tilt R (fun i => -d i)

theorem corrected (R : Law I) (d : I → ℝ) : tilt (compensate R d) d = R := by
  simpa only [compensate, neg_neg] using undo R (fun i => -d i)

theorem optimal_with_edit (R P : Law I) (d : I → ℝ) :
    value R (tilt P d) ≤ value R (tilt (compensate R d) d) := by
  rw [corrected]
  exact optimal R _

theorem compensation_iff (R P : Law I) (d : I → ℝ) :
    value R (tilt P d) = value R R ↔ P = compensate R d := by
  rw [optimal_iff]
  constructor
  · intro h
    rw [← h, compensate, undo]
  · rintro rfl
    exact corrected R d

theorem expected_interaction (R P Q : Law I) (d : I → ℝ) (y : I) :
    interaction P Q d y =
    (value R (tilt Q d) - value R Q) - (value R (tilt P d) - value R P) := by
  have h : (∑ i, R.p i * interaction P Q d i) = interaction P Q d y := by
    calc
      _ = ∑ i, R.p i * interaction P Q d y := by simp only [cross_difference]
      _ = _ := by rw [← sum_mul, R.mass, one_mul]
  rw [← h]
  simp only [interaction, gain, value, mul_sub, sum_sub_distrib]

theorem compensation_sum (R : Law I) (d : I → ℝ) (y : I) :
    interaction R (compensate R d) d y = kl R (compensate R d) + kl R (tilt R d) := by
  rw [expected_interaction R, corrected, ← score_gap, ← score_gap]
  ring

theorem compensation_positive (R : Law I) (d : I → ℝ) (y : I)
    (h : ¬ ∃ c, ∀ i, d i = c) :
    0 < interaction R (compensate R d) d y := by
  rw [compensation_sum]
  have hp : 0 < kl R (tilt R d) := (kl_nonnegative R _).lt_of_ne
    (fun z => h ((constant_iff R d).mp ((kl_zero R _).mp z.symm)))
  exact add_pos_of_nonneg_of_pos (kl_nonnegative R _) hp

#print axioms score_gap
#print axioms slack_nonnegative
#print axioms sum_slack
#print axioms kl_nonnegative
#print axioms kl_zero
#print axioms optimal
#print axioms optimal_iff
#print axioms corrected
#print axioms optimal_with_edit
#print axioms compensation_iff
#print axioms expected_interaction
#print axioms compensation_sum
#print axioms compensation_positive

end Vote
