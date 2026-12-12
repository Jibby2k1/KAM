import Mathlib.Data.Real.Basic
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Axes
noncomputable section
-- Unit line relative to truth. Swapping priors takes (a,b) to (-b,a).
theorem ambiguity (a b : ℝ) (h : a^2+b^2=1) :
    (b^2+a^2)/2 = 1/2 ∧ (1/2 ≤ b^2 ∨ 1/2 ≤ a^2) := by
  constructor
  · linarith
  · by_cases e : 1/2 ≤ b^2
    · exact Or.inl e
    · exact Or.inr (by linarith)

def deviation (a b d m : ℝ) :=
  (d*(a^2-b^2)-m)^2+(d*(2*a*b))^2

theorem decomposition (a b d m : ℝ) (h : a^2+b^2=1) :
    deviation a b d m = (d-m*(a^2-b^2))^2 + 4*m^2*a^2*b^2 := by
  unfold deviation
  linear_combination (d^2-m^2)*(a^2+b^2+1)*h

theorem hemisphere (a b d m : ℝ)
    (hd : 0 ≤ d) (hm : 0 ≤ m) (e : deviation a b d m < m^2) :
    b^2 < a^2 := by
  by_contra bad
  have k := mul_nonpos_of_nonneg_of_nonpos hd (sub_nonpos.mpr (le_of_not_gt bad))
  unfold deviation at e
  nlinarith [mul_nonpos_of_nonneg_of_nonpos hm k, sq_nonneg (d*(a^2-b^2)),sq_nonneg (d*(2*a*b))]

theorem localBound (a b d m : ℝ) (h : a^2+b^2=1)
    (hd : 0 ≤ d) (hm : 0 ≤ m) (e : deviation a b d m < m^2) :
    2*m^2*b^2 ≤ deviation a b d m := by
  have k : 0 ≤ 4*a^2-2 := by linarith [hemisphere a b d m hd hm e]
  rw [decomposition a b d m h]
  nlinarith [mul_nonneg k (sq_nonneg (m*b)),sq_nonneg (d-m*(a^2-b^2))]

theorem signChoice (a b u v : ℝ)
    (e : (u-a)^2+(v-b)^2 < (a-b)^2/2)
    (f : (u-a)^2+(v-b)^2 < (a+b)^2/2)
    (g : b^2 < a^2) : v^2 < u^2 := by
  have p : 0 < (u-v)*(a-b) := by nlinarith [sq_nonneg (u-v),sq_nonneg (u-a+v-b)]
  have q : 0 < (u+v)*(a+b) := by nlinarith [sq_nonneg (u+v),sq_nonneg (u-a-(v-b))]
  have z : 0 < (u^2-v^2)*(a^2-b^2) := by
    convert mul_pos p q using 1
    ring
  exact sub_pos.mp (pos_of_mul_pos_left z (sub_nonneg.mpr g.le))
#print axioms ambiguity
#print axioms decomposition
#print axioms hemisphere
#print axioms localBound
#print axioms signChoice
end
end Axes
