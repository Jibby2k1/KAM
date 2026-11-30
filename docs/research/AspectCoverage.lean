import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The coverage term scores each query aspect by its best selected item.
The additive relevance term has the same marginal in every selected set.
-/

namespace KAM.AspectCoverage

open scoped BigOperators

variable {I : Type*}

noncomputable def marginal (aspects : Finset I) (current candidate : I → ℝ) : ℝ :=
  ∑ i ∈ aspects, (max (current i) (candidate i) - current i)

theorem individual_gain_nonnegative (current candidate : ℝ) :
    0 ≤ max current candidate - current :=
  sub_nonneg.mpr (le_max_left _ _)

theorem individual_gain_antitone (earlier later candidate : ℝ) (nested : earlier ≤ later) :
    max later candidate - later ≤ max earlier candidate - earlier := by
  by_cases above : candidate ≤ later
  · rw [max_eq_left above, sub_self]
    exact individual_gain_nonnegative _ _
  · have beyond : later ≤ candidate := le_of_not_ge above
    rw [max_eq_right beyond, max_eq_right (nested.trans beyond)]
    linarith

/-- Expanding a selected set can only raise the current per-aspect maxima.
    Under that condition each candidate's remaining coverage gain decreases. -/
theorem aspect_marginal_diminishes (aspects : Finset I) (smaller larger candidate : I → ℝ)
    (nested : ∀ i, smaller i ≤ larger i) :
    marginal aspects larger candidate ≤ marginal aspects smaller candidate := by
  exact Finset.sum_le_sum (fun i _ => individual_gain_antitone _ _ _ (nested i))

theorem aspect_plus_relevance_diminishes (aspects : Finset I) (smaller larger candidate : I → ℝ)
    (mix relevance : ℝ) (nonnegative : 0 ≤ mix) (nested : ∀ i, smaller i ≤ larger i) :
    mix * marginal aspects larger candidate + relevance ≤
      mix * marginal aspects smaller candidate + relevance := by
  exact add_le_add_right (mul_le_mul_of_nonneg_left
    (aspect_marginal_diminishes aspects smaller larger candidate nested) nonnegative) _

/-- If the best remaining item accounts for at least an inverse-budget share
    of the deficit, the greedy update contracts that deficit by one such share. -/
theorem greedy_deficit_step (opt current gain budget : ℝ)
    (share : (opt - current) / budget ≤ gain) :
    opt - (current + gain) ≤ (1 - 1 / budget) * (opt - current) := by
  have h : 1 / budget * (opt - current) = (opt - current) / budget := by ring
  rw [sub_mul, one_mul, h]
  linarith

/-- Iterating a nonnegative contraction gives a geometric residual bound. -/
theorem greedy_deficit_iterate (deficit : ℕ → ℝ) (factor : ℝ) (nonnegative : 0 ≤ factor)
    (contract : ∀ n, deficit (n + 1) ≤ factor * deficit n) (steps : ℕ) :
    deficit steps ≤ factor ^ steps * deficit 0 := by
  induction steps with
  | zero => simp
  | succ n ih =>
      calc
        deficit (n + 1) ≤ factor * deficit n := contract n
        _ ≤ factor * (factor ^ n * deficit 0) := mul_le_mul_of_nonneg_left ih nonnegative
        _ = factor ^ (n + 1) * deficit 0 := by rw [pow_succ]; ring

end KAM.AspectCoverage
