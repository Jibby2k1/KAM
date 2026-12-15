import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
namespace Trust
open Real
noncomputable section
def mix (a b : ℝ) := (a+b)/2
def step (a b p q : ℝ) := (a*p + b*q)/(a+b)
theorem update (a b p q : ℝ) (ha : 0 < a) (hb : 0 < b) :
    mix a b * step a b p q = mix (a*p) (b*q) := by
  have h := add_pos ha hb
  unfold mix step
  field_simp
theorem regret (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    -log (mix a b) < min (-log a) (-log b) + log 2 := by
  have h : (0:ℝ) < 2 := by norm_num
  have bound (x : ℝ) (hx : 0 < x) (lt : x/2 < mix a b) :
      -log (mix a b) < -log x + log 2 := by
    have z := Real.log_lt_log (div_pos hx h) lt
    rw [log_div hx.ne' h.ne'] at z
    linarith
  rw [← min_add_add_right]
  exact lt_min (bound a ha (by unfold mix; linarith)) (bound b hb (by unfold mix; linarith))
theorem factor (a b u v : ℝ) :
    mix a b * mix u v - mix (a*u) (b*v) = (a-b)*(v-u)/4 := by
  unfold mix
  ring
end
end Trust
#print axioms Trust.update
#print axioms Trust.regret
#print axioms Trust.factor
