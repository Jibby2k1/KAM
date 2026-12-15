import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
namespace PairQuery
variable {E : Type*} [NormedAddCommGroup E]
theorem bounds (h : E → E) (L : ℝ)
    (small : ∀ x y, ‖h x - h y‖ ≤ L * ‖x - y‖) (x y : E) :
    (1-L)*‖x-y‖ ≤ ‖(x+h x)-(y+h y)‖ ∧
    ‖(x+h x)-(y+h y)‖ ≤ (1+L)*‖x-y‖ := by
  rw [add_sub_add_comm]
  have hl := norm_sub_le ((x-y)+(h x-h y)) (h x-h y)
  rw [add_sub_cancel_right] at hl
  constructor <;> linarith [small x y, norm_add_le (x-y) (h x-h y)]
theorem noCollapse (h : E → E) (L : ℝ) (hlt : L < 1)
    (small : ∀ x y, ‖h x - h y‖ ≤ L * ‖x - y‖) :
    Function.Injective (fun x => x+h x) := by
  intro x y he
  have hl := (bounds h L small x y).1
  change x+h x = y+h y at he
  rw [he, sub_self, norm_zero] at hl
  by_contra hne
  exact (not_lt_of_ge hl) (mul_pos (sub_pos.mpr hlt) (norm_pos_iff.mpr (sub_ne_zero.mpr hne)))
noncomputable def shear (t : ℝ) (p : ℝ × ℝ) := (p.1, p.2 + t * |p.1|)
theorem undo (t : ℝ) (p : ℝ × ℝ) : shear (-t) (shear t p) = p := by
  ext <;> simp [shear]
theorem wins :
    0 < (shear (1/2) (-1,-1/4)).2 ∧
    (shear (1/2) (0,-1/4)).2 < 0 ∧
    0 < (shear (1/2) (1,-1/4)).2 := by
  norm_num [shear]
theorem affineFails (a b : ℝ) (left : 0 < a*(-1)+b) (right : 0 < a*1+b) :
    0 < a*0+b := by linarith
end PairQuery
#print axioms PairQuery.bounds
#print axioms PairQuery.noCollapse
#print axioms PairQuery.undo
#print axioms PairQuery.wins
#print axioms PairQuery.affineFails
