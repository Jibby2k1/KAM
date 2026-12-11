import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace NativeLossGuard

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- If the protected directional derivative is positive on an Adam proposal,
    its metric-normal correction reaches the zero-derivative boundary. -/
theorem boundary
    (b : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (normal proposal : E)
    (positive : 0 < b normal normal) :
    b normal (proposal - (b normal proposal / b normal normal) • normal) = 0 := by
  rw [map_sub, map_smul]
  change b normal proposal - (b normal proposal / b normal normal) * b normal normal = 0
  rw [div_mul_cancel₀ _ positive.ne', sub_self]

/-- Under the local predictive metric, the feasible boundary correction
    minimizes deviation from the proposal among all feasible alternatives.
    The hypothesis says the proposal is on the harmful side of the boundary. -/
theorem nearest_feasible
    (b : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (normal proposal alternative : E) (scale : ℝ)
    (symmetric : ∀ x y, b x y = b y x) (nonnegative : ∀ x, 0 ≤ b x x)
    (scale_nonnegative : 0 ≤ scale)
    (on_boundary : b normal (proposal - scale • normal) = 0)
    (feasible : b normal alternative ≤ 0) :
    b (scale • normal) (scale • normal) ≤
      b (alternative - proposal) (alternative - proposal) := by
  let candidate := proposal - scale • normal
  let gap := alternative - candidate
  have hgap : b normal gap ≤ 0 := by
    change b normal (alternative - (proposal - scale • normal)) ≤ 0
    rw [map_sub, on_boundary, sub_zero]
    exact feasible
  have cross : b (scale • normal) gap ≤ 0 := by
    rw [map_smul, LinearMap.smul_apply]
    exact mul_nonpos_of_nonneg_of_nonpos scale_nonnegative hgap
  have equal : alternative - proposal = gap - scale • normal := by
    dsimp [gap, candidate]
    abel
  rw [equal]
  simp only [map_sub, LinearMap.sub_apply]
  rw [symmetric gap (scale • normal)]
  linarith [nonnegative gap]

end NativeLossGuard

#print axioms NativeLossGuard.boundary
#print axioms NativeLossGuard.nearest_feasible
