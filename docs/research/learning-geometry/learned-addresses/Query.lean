import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
namespace Address
theorem rescale (u v a : ℝ) : u+v+a*(u-v) = (1+a)*u+(1-a)*v := by ring
theorem additiveSquare (f g : ℝ → ℝ) (x y z w : ℝ) :
  (f x + g z)+(f y+g w)-(f x+g w)-(f y+g z)=0 := by ring
noncomputable def q (a u v : ℝ) := u+v+a*|u-v|
theorem hingeSquare (a : ℝ) :
    q a 1 1 + q a (-1) (-1) - q a 1 (-1) - q a (-1) 1 = -4*a := by
  unfold q
  norm_num
  ring
theorem noAbsorb (a : ℝ) (ha : a ≠ 0) (f g : ℝ → ℝ) :
    ¬ (∀ u v, q a u v = f u + g v) := by
  intro h
  have b := hingeSquare a
  simp_rw [h] at b
  exact ha (by linarith)
#print axioms rescale
#print axioms additiveSquare
#print axioms hingeSquare
#print axioms noAbsorb
end Address
