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

end KAM.LearningDynamics
