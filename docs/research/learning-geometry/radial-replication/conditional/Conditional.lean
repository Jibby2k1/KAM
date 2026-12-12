import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Conditional
-- D is the total signed contribution of the three distractors for nuisance +1.
theorem paired_loss_margin (g w D : ℝ) :
    (g*(w+D) + g*(w-D))/2 = g*w := by ring

theorem directions (g w D : ℝ) (hw : 0 ≤ w) :
    (0 < g*(w+D) ∧ 0 < g*(w-D)) ↔ (0 < g ∧ |D| < w) := by
  constructor
  · rintro ⟨hp,hm⟩
    have h : 0 < g*w := by rw [← paired_loss_margin g w D]; linarith
    have hg := pos_of_mul_pos_left h hw
    have hp' := pos_of_mul_pos_right hp hg.le
    have hm' := pos_of_mul_pos_right hm hg.le
    exact ⟨hg,abs_lt.mpr ⟨by linarith, by linarith⟩⟩
  · rintro ⟨hg,hd⟩
    obtain ⟨a,b⟩ := abs_lt.mp hd
    exact ⟨mul_pos hg (by linarith),mul_pos hg (by linarith)⟩

theorem not_majority : ∃ w a b c : ℝ, w+a+b+c=1 ∧ 0<a ∧ 0<b ∧ 0<c ∧
    |a+b-c| < w ∧ w < 1/2 := by
  refine ⟨1/4,1/4,1/8,3/8,?_,?_,?_,?_,abs_lt.mpr ⟨?_,?_⟩,?_⟩ <;> linarith
#print axioms paired_loss_margin
#print axioms directions
#print axioms not_majority
end Conditional
