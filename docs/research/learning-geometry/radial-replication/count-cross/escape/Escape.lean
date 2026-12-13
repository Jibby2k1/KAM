import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
One fixed context and outcome. n is the context count, k the count of the
observed continuation, p the fixed shorter-context probability, t the
positive smoothing mass. The sharp threshold requires no assumption about
how t was chosen. When a context is absent the implementation floors both
masses to one. Any positive masses return the same fallback for n=k=0.
The unseen-outcome multiplier and log gain require p > 0.
-/
namespace Escape
noncomputable section
def prob (n k p t : ℝ) := (k+t*p)/(n+t)
def factor (n t : ℝ) := 2*(n+t)/(n+2*t)
variable {n t p : ℝ} (hn : 0 ≤ n) (ht : 0 < t)
include hn ht

theorem difference (k p : ℝ) :
    prob n k p (2*t) - prob n k p t =
      t*(n*p-k)/((n+t)*(n+2*t)) := by
  unfold prob
  field_simp
  ring

theorem improves (k p : ℝ) :
    prob n k p t < prob n k p (2*t) ↔ k < n*p := by
  rw [← sub_pos,difference hn ht,div_pos_iff_of_pos_right (by positivity),
      mul_pos_iff_of_pos_left ht,sub_pos]

theorem unchanged (k p : ℝ) :
    prob n k p (2*t) = prob n k p t ↔ n*p = k := by
  rw [← sub_eq_zero,difference hn ht,div_eq_zero_iff,mul_eq_zero,
      or_iff_right ht.ne',or_iff_left (ne_of_gt (by positivity)),sub_eq_zero]

theorem bounds :
    1 ≤ factor n t ∧ factor n t < 2 ∧ (1 < factor n t ↔ 0 < n) := by
  have hd : 0 < n+2*t := by positivity
  unfold factor
  rw [le_div_iff₀ hd,div_lt_iff₀ hd,lt_div_iff₀ hd]
  refine ⟨by linarith,by linarith,?_⟩
  constructor <;> intro h <;> linarith

theorem multiplier (hp : 0 < p) :
    prob n 0 p (2*t) / prob n 0 p t = factor n t := by
  unfold prob factor
  simp only [zero_add]
  field_simp

theorem gain (hp : 0 < p) :
    let g := - Real.log (prob n 0 p t) - (- Real.log (prob n 0 p (2*t)))
    g = Real.log (factor n t) ∧ 0 ≤ g ∧ g < Real.log 2 := by
  have hp1 : 0 < prob n 0 p t := by unfold prob; positivity
  have hp2 : 0 < prob n 0 p (2*t) := by unfold prob; positivity
  have hg : -Real.log (prob n 0 p t) - (-Real.log (prob n 0 p (2*t))) =
      Real.log (factor n t) := by
    rw [← multiplier hn ht hp,Real.log_div hp2.ne' hp1.ne']
    ring
  obtain ⟨hl,hu,_⟩ := bounds hn ht
  dsimp only
  rw [hg]
  exact ⟨rfl,Real.log_nonneg hl,Real.log_lt_log (by linarith) hu⟩

omit hn in
theorem absent (p : ℝ) : prob 0 0 p t = p := by
  unfold prob
  field_simp
  ring

end
end Escape
#print axioms Escape.difference
#print axioms Escape.improves
#print axioms Escape.unchanged
#print axioms Escape.bounds
#print axioms Escape.multiplier
#print axioms Escape.gain
#print axioms Escape.absent
