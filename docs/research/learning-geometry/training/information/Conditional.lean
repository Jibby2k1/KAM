import Evidence
open Real Finset
noncomputable section
namespace Predict
variable {I E Z : Type} [Fintype I] [Fintype E] [Fintype Z]

/-- S is the state law, W the evidence law at each state, and R the answer law
    at each state and evidence value. Both readers use the same joint law. -/
def conditionalInfo (S : Mass Z) (W : Z → Mass E) (R : Z → E → Law I) :=
  ∑ z, S.w z * info (W z) (R z)

def predictiveGain (S : Mass Z) (W : Z → Mass E) (R : Z → E → Law I)
    (P : Z → Law I) (Q : Z → E → Law I) :=
  ∑ z, S.w z * gain (W z) (R z) (P z) (Q z)

theorem joint_expansion (S : Mass Z) (W : Z → Mass E) (R : Z → E → Law I)
    (P : Z → Law I) (Q : Z → E → Law I) :
    predictiveGain S W R P Q =
    ∑ z, ∑ e, ∑ y, (S.w z * (W z).w e * (R z e).p y) *
      (log ((Q z e).p y) - log ((P z).p y)) := by
  simp only [predictiveGain, direct_gain, mul_sum, mul_assoc]

theorem predictive_identity (S : Mass Z) (W : Z → Mass E) (R : Z → E → Law I)
    (P : Z → Law I) (Q : Z → E → Law I) :
    predictiveGain S W R P Q = conditionalInfo S W R +
      (∑ z, S.w z * kl (mixture (W z) (R z)) (P z)) -
      ∑ z, S.w z * ∑ e, (W z).w e * kl (R z e) (Q z e) := by
  simp only [predictiveGain, conditionalInfo, local_identity, errorAfter,
    mul_sub, mul_add, sum_sub_distrib, sum_add_distrib]

theorem conditional_nonnegative (S : Mass Z) (W : Z → Mass E) (R : Z → E → Law I) :
    0 ≤ conditionalInfo S W R :=
  sum_nonneg fun z _ => mul_nonneg (S.nonneg z) (information_nonnegative _ _)

theorem conditional_zero (S : Mass Z) (W : Z → Mass E) (R : Z → E → Law I) :
    conditionalInfo S W R = 0 ↔
    ∀ z, 0 < S.w z → ∀ e, 0 < (W z).w e → R z e = mixture (W z) (R z) := by
  rw [conditionalInfo, sum_eq_zero_iff_of_nonneg (fun z _ =>
    mul_nonneg (S.nonneg z) (information_nonnegative _ _))]
  constructor
  · intro h z hz
    exact (information_zero _ _).mp ((mul_eq_zero.mp (h z (mem_univ z))).resolve_left hz.ne')
  · intro h z _
    rcases (S.nonneg z).eq_or_lt with hz|hp
    · rw [← hz, zero_mul]
    · rw [(information_zero _ _).mpr (h z hp), mul_zero]

theorem bayes_identity (S : Mass Z) (W : Z → Mass E) (R : Z → E → Law I) :
    predictiveGain S W R (fun z => mixture (W z) (R z)) R = conditionalInfo S W R := by
  simp only [predictiveGain, conditionalInfo, perfect_readers]

theorem bayes_bound (S : Mass Z) (W : Z → Mass E) (R Q : Z → E → Law I) :
    predictiveGain S W R (fun z => mixture (W z) (R z)) Q ≤ conditionalInfo S W R :=
  sum_le_sum fun z _ => mul_le_mul_of_nonneg_left (perfect_baseline _ _ _) (S.nonneg z)

variable [DecidableEq E]

theorem deterministic_zero (S : Mass Z) (v : Z → E) (R : Z → E → Law I) :
    conditionalInfo S (fun z => point (v z)) R = 0 := by
  simp [conditionalInfo, point_information]

theorem deterministic_gain (S : Mass Z) (v : Z → E) (R : Z → E → Law I)
    (P : Z → Law I) (Q : Z → E → Law I) :
    predictiveGain S (fun z => point (v z)) R P Q =
      ∑ z, S.w z * (kl (R z (v z)) (P z) - kl (R z (v z)) (Q z (v z))) := by
  simp only [predictiveGain, point_gain]

#print axioms joint_expansion
#print axioms predictive_identity
#print axioms conditional_nonnegative
#print axioms conditional_zero
#print axioms bayes_identity
#print axioms bayes_bound
#print axioms deterministic_zero
#print axioms deterministic_gain

end Predict
