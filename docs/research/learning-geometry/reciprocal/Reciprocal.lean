import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
namespace Reciprocal
-- Rows index training assignment and columns index the weights used for scoring.
def gap (a b c d : ℝ) : ℝ := (b-a)+(c-d)
theorem separable (a b c d : ℝ) :
    gap a b c d = 0 ↔ ∃ x y u v : ℝ, a=x+u ∧ b=x+v ∧ c=y+u ∧ d=y+v := by
  unfold gap
  constructor
  · intro h
    exact ⟨a,c,0,b-a,by ring,by ring,by ring,by linarith⟩
  · rintro ⟨x,y,u,v,rfl,rfl,rfl,rfl⟩
    ring
theorem oneSide (t : ℝ) (h : 0 < t) :
    t-0 > 0 ∧ gap t 0 t 0 = 0 := by
  unfold gap
  constructor <;> linarith
theorem reciprocal (a b c d : ℝ) (h : a < b) (k : d < c) :
    0 < gap a b c d := add_pos (sub_pos.mpr h) (sub_pos.mpr k)
theorem tolerance (a b c d b' d' e f : ℝ)
    (p : |b'-b| ≤ e) (q : |d'-d| ≤ f) :
    |gap a b' c d' - gap a b c d| ≤ e+f := by
  unfold gap
  rw [show b'-a+(c-d')-(b-a+(c-d)) = (b'-b)-(d'-d) by ring]
  exact le_trans (abs_sub _ _) (add_le_add p q)
end Reciprocal
#print axioms Reciprocal.separable
#print axioms Reciprocal.oneSide
#print axioms Reciprocal.reciprocal
#print axioms Reciprocal.tolerance
