import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators
open Finset

namespace PredictiveVariance

variable {T : Type*} [Fintype T]

noncomputable def mean (p z : T → ℝ) : ℝ := ∑ i, p i * z i

/-- The raw second moment minus squared mean equals the centered energy. -/
theorem centered (p z : T → ℝ) (h : ∑ i, p i = 1) :
    (∑ i, p i * (z i - mean p z)^2) = (∑ i, p i * (z i)^2) - (mean p z)^2 := by
  let m := mean p z
  change (∑ i, p i * (z i - m)^2) = (∑ i, p i * (z i)^2) - m^2
  have expand : (∑ i, p i * (z i - m)^2) =
      ∑ i, (p i * (z i)^2 - (p i * z i) * (2*m) + p i * m^2) := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [expand, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← sum_mul, h]
  change (∑ i, p i * (z i)^2) - m * (2*m) + 1*m^2 =
    (∑ i, p i * (z i)^2) - m^2
  ring

/-- The metric is invariant to a common logit shift. -/
theorem common_shift (p z : T → ℝ) (h : ∑ i, p i = 1) (b : ℝ) :
    (∑ i, p i * (z i + b - mean p (fun j => z j + b))^2) =
      ∑ i, p i * (z i - mean p z)^2 := by
  have hm : mean p (fun i => z i + b) = mean p z + b := by
    unfold mean
    simp_rw [mul_add, sum_add_distrib, ← sum_mul, h, one_mul]
  rw [hm]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem variance_nonneg (p z : T → ℝ) (h : ∑ i, p i = 1) (hp : ∀ i, 0 ≤ p i) :
    0 ≤ (∑ i, p i * (z i)^2) - (mean p z)^2 := by
  rw [← centered p z h]
  exact sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)

/-- For normalized teacher weights, the change in target NLL is the
    teacher divergence plus the signed target residual. The scalars
    a and b are the teacher and candidate log partition functions. -/
theorem target_loss_decomposition (p teacher candidate : T → ℝ)
    (h : ∑ i, p i = 1) (target : T) (a b : ℝ) :
    (b - candidate target) - (a - teacher target) =
      (∑ i, p i * ((teacher i - a) - (candidate i - b))) +
      (∑ i, p i * (candidate i - teacher i)) -
      (candidate target - teacher target) := by
  have hs : (∑ i, p i * ((teacher i - a) - (candidate i - b))) +
      (∑ i, p i * (candidate i - teacher i)) = b-a := by
    rw [← Finset.sum_add_distrib]
    calc
      _ = ∑ i, p i * (b-a) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = b-a := by rw [← Finset.sum_mul, h, one_mul]
  rw [hs]
  ring

end PredictiveVariance

#print axioms PredictiveVariance.centered
#print axioms PredictiveVariance.common_shift
#print axioms PredictiveVariance.variance_nonneg

#print axioms PredictiveVariance.target_loss_decomposition
