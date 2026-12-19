import Laws
open Real Finset
noncomputable section
namespace Predict
variable {I E : Type} [Fintype I] [Fintype E]

def info (W : Mass E) (R : E → Law I) :=
  ∑ e, W.w e * kl (R e) (mixture W R)

def errorAfter (W : Mass E) (R Q : E → Law I) :=
  ∑ e, W.w e * kl (R e) (Q e)

def gain (W : Mass E) (R : E → Law I) (P : Law I) (Q : E → Law I) :=
  ∑ e, W.w e * (value (R e) (Q e) - value (R e) P)

theorem direct_gain (W : Mass E) (R : E → Law I) (P : Law I) (Q : E → Law I) :
    gain W R P Q = ∑ e, W.w e *
      ∑ y, (R e).p y * (log ((Q e).p y) - log (P.p y)) := by
  simp only [gain, value, mul_sub, sum_sub_distrib]

theorem information_nonnegative (W : Mass E) (R : E → Law I) : 0 ≤ info W R :=
  sum_nonneg fun e _ => mul_nonneg (W.nonneg e) (kl_nonnegative _ _)

theorem information_zero (W : Mass E) (R : E → Law I) :
    info W R = 0 ↔ ∀ e, 0 < W.w e → R e = mixture W R := by
  rw [info, sum_eq_zero_iff_of_nonneg (fun e _ =>
    mul_nonneg (W.nonneg e) (kl_nonnegative _ _))]
  constructor
  · intro h e he
    exact ((kl_zero _ _).mp ((mul_eq_zero.mp (h e (mem_univ e))).resolve_left he.ne')).symm
  · intro h e _
    rcases (W.nonneg e).eq_or_lt with hz|hp
    · rw [← hz, zero_mul]
    · rw [(kl_zero _ _).mpr (h e hp).symm, mul_zero]

theorem local_identity (W : Mass E) (R : E → Law I) (P : Law I) (Q : E → Law I) :
    gain W R P Q = info W R + kl (mixture W R) P - errorAfter W R Q := by
  simp only [gain, info, errorAfter, ← score_gap, mix_score W R P,
    mix_score W R (mixture W R), mul_sub, sum_sub_distrib]
  ring

theorem perfect_readers (W : Mass E) (R : E → Law I) :
    gain W R (mixture W R) R = info W R := by
  rw [local_identity]
  simp [errorAfter, kl]

theorem perfect_baseline (W : Mass E) (R Q : E → Law I) :
    gain W R (mixture W R) Q ≤ info W R := by
  rw [local_identity, (kl_zero _ _).mpr rfl, add_zero]
  exact sub_le_self _ (sum_nonneg fun e _ => mul_nonneg (W.nonneg e) (kl_nonnegative _ _))

variable [DecidableEq E]
def point (a : E) : Mass E where
  w e := if e = a then 1 else 0
  nonneg e := by split <;> norm_num
  mass := by simp

theorem point_mixture (a : E) (R : E → Law I) : mixture (point a) R = R a := by
  apply law_ext
  intro i
  simp [mixture, point]

theorem point_information (a : E) (R : E → Law I) : info (point a) R = 0 := by
  rw [info, point_mixture]
  simp [point, kl]

theorem point_gain (a : E) (R : E → Law I) (P : Law I) (Q : E → Law I) :
    gain (point a) R P Q = kl (R a) P - kl (R a) (Q a) := by
  rw [local_identity, point_information, point_mixture, zero_add]
  simp [errorAfter, point]

theorem useful_without_information (a : E) (R : E → Law I) (P : Law I)
    (h : P ≠ R a) :
    info (point a) R = 0 ∧ 0 < gain (point a) R P R := by
  refine ⟨point_information a R, ?_⟩
  rw [point_gain, (kl_zero _ (R a)).mpr rfl, sub_zero]
  exact (kl_nonnegative _ _).lt_of_ne (fun hz => h ((kl_zero _ _).mp hz.symm))

#print axioms direct_gain
#print axioms information_nonnegative
#print axioms information_zero
#print axioms local_identity
#print axioms perfect_readers
#print axioms perfect_baseline
#print axioms point_mixture
#print axioms point_information
#print axioms point_gain
#print axioms useful_without_information

end Predict
