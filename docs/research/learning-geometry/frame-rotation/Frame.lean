import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Frame

noncomputable def rotate (c s x y : ℝ) : ℝ × ℝ := (c*x - s*y, s*x + c*y)
noncomputable def moment (b v x y : ℝ) := b*v + (1-b)*((x^2 + y^2)/2)
theorem norm (c s x y : ℝ) (orth : c^2 + s^2 = 1) :
    (rotate c s x y).1^2 + (rotate c s x y).2^2 = x^2+y^2 := by
  unfold rotate
  simp only
  calc
    _ = (c^2+s^2)*(x^2+y^2) := by ring
    _ = _ := by rw [orth, one_mul]

theorem variance (c s b v x y : ℝ) (orth : c^2 + s^2 = 1) :
    moment b v (rotate c s x y).1 (rotate c s x y).2 = moment b v x y := by
  unfold moment
  rw [norm c s x y orth]

theorem sharedStep (c s a x y u v : ℝ) :
    rotate c s (x-a*u) (y-a*v) =
      ((rotate c s x y).1-a*(rotate c s u v).1,
       (rotate c s x y).2-a*(rotate c s u v).2) := by
  unfold rotate
  apply Prod.ext <;> simp only <;> ring

theorem coordinateFailure (e : ℝ) (he : 0 ≤ e) :
    (3/5:ℝ)/(3/5+e) > (rotate (3/5) (4/5) (1/(1+e)) 0).1 := by
  have a : 0 < (3/5:ℝ)+e := by linarith
  have b : 0 < 1+e := by linarith
  unfold rotate
  simp only [mul_zero, sub_zero, ← mul_div_assoc, mul_one]
  exact (div_lt_div_iff₀ b a).mpr (by linarith)

#print axioms norm
#print axioms variance
#print axioms sharedStep
#print axioms coordinateFailure
end Frame
