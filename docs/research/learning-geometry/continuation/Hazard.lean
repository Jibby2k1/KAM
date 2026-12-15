import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Hazard
open Real
variable {ι : Type} [Fintype ι]

-- Within-class distributions are fixed. Class masses sum to one.
theorem normalized (p : ℝ) (f g : ι → ℝ) (hf : ∑ i, f i = 1) (hg : ∑ i, g i = 1) :
    (∑ i, (p * f i + (1-p) * g i)) = 1 := by
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hf, hg]
  ring

-- For a realized class, changing its mass is the entire log loss change.
theorem saving (p q r : ℝ) (hp : 0 < p) (hq : 0 < q) (hr : 0 < r) :
    -log (p*r) - (-log (q*r)) = -log p - (-log q) := by
  rw [log_mul hp.ne' hr.ne', log_mul hq.ne' hr.ne']
  ring

-- A common mass multiplier preserves the within-class odds.
theorem odds (p r s : ℝ) (hp : 0 < p) :
    p*r / (p*s) = r / s := by
  exact mul_div_mul_left r s hp.ne'

#print axioms normalized
#print axioms saving
#print axioms odds
end Hazard
