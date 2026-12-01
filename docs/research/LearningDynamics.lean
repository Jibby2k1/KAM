import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith

/-!
The row is the positive Dirichlet pseudocount plus observed transition counts.
These statements verify normalization and single-transition updates of the
predictive row once the pseudocount representation is supplied.
-/

namespace KAM.LearningDynamics

noncomputable def predictive {State : Type*} [Fintype State] (weights : State → ℝ) (next : State) : ℝ :=
  weights next / ∑ j, weights j

theorem posterior_normalized {State : Type*} [Fintype State] [Nonempty State]
    (weights : State → ℝ) (positive : ∀ j, 0 < weights j) :
    ∑ j, predictive weights j = 1 := by
  unfold predictive
  simp only [div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ (Finset.sum_pos (fun j _ => positive j) Finset.univ_nonempty).ne'

theorem observation_increases_predictive (count total : ℝ)
    (positiveTotal : 0 < total) (otherMass : count < total) :
    count / total < (count + 1) / (total + 1) := by
  have newTotal : 0 < total + 1 := by linarith
  rw [div_lt_div_iff₀ positiveTotal newTotal]
  nlinarith

theorem other_successor_decreases_predictive (count total : ℝ)
    (positiveCount : 0 < count) (positiveTotal : 0 < total) :
    count / (total + 1) < count / total := by
  have newTotal : 0 < total + 1 := by linarith
  rw [div_lt_div_iff₀ newTotal positiveTotal]
  nlinarith

/-- Setting a scalar residual gate to zero makes its output constant in an
expert coordinate, holding the rest of the computation fixed. -/
theorem zero_gate_zero_expert_derivative (x theta : ℝ) (memory : ℝ → ℝ) :
    HasDerivAt (fun w : ℝ => x + 0 * memory w) 0 theta := by
  simpa using (hasDerivAt_const theta x)

/-- The derivative with respect to an independent scalar gate can be nonzero
even at zero gate. -/
theorem independent_gate_derivative (base memory gate : ℝ) :
    HasDerivAt (fun w : ℝ => base + w * memory) memory gate := by
  have linear : HasDerivAt (fun w : ℝ => w) 1 gate := hasDerivAt_id gate
  simpa using (linear.mul_const memory).const_add base

/-- Equal sufficient counts at the same current state yield the same predictive row. -/
theorem equal_predictive_from_current_row {State : Type*} [Fintype State]
    (prior : State → State → ℝ) (a b : State → State → ℝ) (current next : State)
    (counts : ∀ j, a current j = b current j) :
    predictive (fun j => prior current j + a current j) next =
      predictive (fun j => prior current j + b current j) next := by
  have same : (fun j => prior current j + a current j) = (fun j => prior current j + b current j) := by
    funext j
    rw [counts j]
  rw [same]

/-- For a two-state symmetric unit prior the paths 0,0,0 and 0,1,0
give successor-zero probabilities 3/4 and 1/3 from the same final
state and position. Any one local prediction errs on at least one. -/
theorem same_last_state_probability_floor (p : ℚ) :
    5 / 24 ≤ max |p - 3 / 4| |p - 1 / 3| := by
  have h1 : (3 : ℚ) / 4 - p ≤ |p - 3 / 4| := by
    simpa only [neg_sub] using (neg_le_abs (p - 3 / 4))
  have h2 : p - 1 / 3 ≤ |p - 1 / 3| := le_abs_self _
  have h3 := le_max_left |p - (3 : ℚ) / 4| |p - 1 / 3|
  have h4 := le_max_right |p - (3 : ℚ) / 4| |p - 1 / 3|
  linarith

/-- Centering a live read by a frozen value preserves the live derivative
multiplied by the gate. -/
theorem centered_expert_derivative (x gate theta md : ℝ) (memory : ℝ → ℝ)
    (law : HasDerivAt memory md theta) :
    HasDerivAt (fun w => x + gate * (memory w - memory theta)) (gate * md) theta := by
  exact ((law.sub_const (memory theta)).const_mul gate).const_add x

/-- With two identical read functions the entire centered residual is
the identity as a function of the shared input. -/
theorem centered_input_derivative (gate h : ℝ) (memory : ℝ → ℝ) :
    HasDerivAt (fun x : ℝ => x + gate * (memory x - memory x)) 1 h := by
  simpa using (hasDerivAt_id h)

end KAM.LearningDynamics
