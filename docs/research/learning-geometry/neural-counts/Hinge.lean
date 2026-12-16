import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Hinge
def score (a b x : ℝ) := a*x+(b-a)*max 0 (x-1)
theorem first (a b x : ℝ) (h : x ≤ 1) : score a b x = a*x := by
  rw [score, max_eq_left (by linarith : x-1 ≤ 0)]
  ring
theorem later (a b x : ℝ) (h : 1 ≤ x) : score a b x = a+b*(x-1) := by
  rw [score, max_eq_right (by linarith : 0 ≤ x-1)]
  ring
theorem interpolates (u v : ℝ) :
    score u (v-u) 0 = 0 ∧ score u (v-u) 1 = u ∧ score u (v-u) 2 = v := by
  rw [first _ _ 0 (by norm_num), first _ _ 1 le_rfl, later _ _ 2 (by norm_num)]
  exact ⟨by ring, by ring, by ring⟩
theorem obstruction (u v : ℝ) (h : v ≠ 2*u) :
    ¬ ∃ p q : ℝ, p*0+q = 0 ∧ p*1+q = u ∧ p*2+q = v := by
  rintro ⟨p,q,h0,h1,h2⟩
  apply h
  linarith
#print axioms first
#print axioms later
#print axioms interpolates
#print axioms obstruction
end Hinge
