import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.ExpectedScore

/-- The logit derivative of an expected next-token loss is the
difference between the predicted probability and the detached
target probability. The inner expression is the one-label derivative. -/
theorem expected_logit_derivative {V : Type*} [DecidableEq V] (support : Finset V)
    (prediction target : V → ℝ) (j : V) (present : j ∈ support)
    (normalized : ∑ y ∈ support, target y = 1) :
    (∑ y ∈ support, target y * (prediction j - if y = j then 1 else 0)) =
      prediction j - target j := by
  simp only [mul_sub,Finset.sum_sub_distrib,← Finset.sum_mul,normalized,one_mul]
  congr 1
  simp [mul_ite,present]

/-- A detached copy of the baseline's own distribution supplies no
signed first-order direction in any logit. -/
theorem self_score_zero {V : Type*} [DecidableEq V] (support : Finset V)
    (p : V → ℝ) (j : V) (present : j ∈ support)
    (normalized : ∑ y ∈ support, p y = 1) :
    (∑ y ∈ support, p y * (p j - if y = j then 1 else 0)) = 0 := by
  rw [expected_logit_derivative support p p j present normalized,sub_self]

/-- A target independent of the observation can still carry a nonzero
gradient when its probabilities differ from the baseline. -/
theorem distinct_target_nonzero {V : Type*} [DecidableEq V] (support : Finset V)
    (p q : V → ℝ) (j : V) (present : j ∈ support)
    (normalized : ∑ y ∈ support, q y = 1)
    (different : p j ≠ q j) :
    (∑ y ∈ support, q y * (p j - if y = j then 1 else 0)) ≠ 0 := by
  rw [expected_logit_derivative support p q j present normalized,sub_ne_zero]
  exact different

end KAM.ExpectedScore

#print axioms KAM.ExpectedScore.expected_logit_derivative
#print axioms KAM.ExpectedScore.self_score_zero
#print axioms KAM.ExpectedScore.distinct_target_nonzero
