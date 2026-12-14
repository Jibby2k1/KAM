import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace Residual
open Real
noncomputable def ce (y p : ℝ) := -(y * log p + (1-y) * log (1-p))
noncomputable def kl (p q : ℝ) :=
  p * (log p - log q) + (1-p) * (log (1-p) - log (1-q))
noncomputable def odds (p : ℝ) := log p - log (1-p)
theorem gain (y p q : ℝ) :
    ce y p - ce y q = (y-p)*(odds q - odds p) - kl p q := by
  unfold ce odds kl
  ring

theorem nonnegative (p q : ℝ) (hp : 0 < p) (hp' : p < 1)
    (hq : 0 < q) (hq' : q < 1) : 0 ≤ kl p q := by
  have aux (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
      a-b ≤ a*(log a - log b) := by
    have h := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos hb ha)) ha.le
    rw [log_div hb.ne' ha.ne', mul_sub a (b/a), mul_div_cancel₀ _ ha.ne', mul_one] at h
    rw [← neg_sub (log b), mul_neg, ← neg_sub b]
    exact neg_le_neg h
  have h := add_le_add (aux p q hp hq) (aux (1-p) (1-q) (sub_pos.mpr hp') (sub_pos.mpr hq'))
  rw [show p - q + (1-p - (1-q)) = 0 by ring] at h
  exact h

theorem accounting (y p q ym pm : ℝ) :
    ce y p - ce y q = ((y-ym) - (p-pm) + (ym-pm)) * (odds q - odds p) - kl p q := by
  rw [gain]; ring
#print axioms gain
#print axioms nonnegative
#print axioms accounting
end Residual
