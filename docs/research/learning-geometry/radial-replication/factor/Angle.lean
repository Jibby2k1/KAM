import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
namespace KeyAngle
theorem orthogonal (x y : ℝ) : x * (-y) + y * x = 0 := by ring

theorem alignment (x y c s : ℝ) :
    x * (c*x - s*y) + y * (c*y + s*x) = c * (x^2+y^2) := by ring

theorem energy (x y c s : ℝ) (h : c^2 + s^2 = 1) :
    (c*x - s*y)^2 + (c*y + s*x)^2 = x^2+y^2 := by
  calc
    _ = (c^2+s^2)*(x^2+y^2) := by ring
    _ = _ := by rw [h, one_mul]

theorem separation (x y c s : ℝ) (h : c^2 + s^2 = 1) :
    (c*x - s*y - x)^2 + (c*y + s*x - y)^2 = 2*(1-c)*(x^2+y^2) := by
  calc
    _ = (1-2*c+(c^2+s^2))*(x^2+y^2) := by ring
    _ = _ := by rw [h]; ring
end KeyAngle
#print axioms KeyAngle.orthogonal
#print axioms KeyAngle.alignment
#print axioms KeyAngle.energy
#print axioms KeyAngle.separation
