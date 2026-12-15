import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Anchor
def cost (m y d : ℝ) := (m-y)*d
theorem split (s o x z y : ℝ) : cost s y x - cost o y z =
    cost ((s+o)/2) y (x-z) + (s-o)*((x+z)/2) := by
  unfold cost
  ring

theorem endpoints (s o x z y a : ℝ) :
    cost (a*s+(1-a)*o) y x - cost (a*s+(1-a)*o) y z =
      a*(cost s y x - cost s y z)+(1-a)*(cost o y x - cost o y z) := by
  unfold cost
  ring

theorem bound (s o a m : ℝ) (hs : m ≤ s) (ho : m ≤ o)
    (ha : 0 ≤ a) (hb : a ≤ 1) : m ≤ a*s+(1-a)*o := by
  have u := mul_le_mul_of_nonneg_left hs ha
  have v := mul_le_mul_of_nonneg_left ho (sub_nonneg.mpr hb)
  linarith

theorem varyingWeightPitfall :
    0 < ((2:ℝ)+(-1))/2 ∧ 0 < ((-1:ℝ)+2)/2 ∧ ((-1:ℝ)+(-1))/2 < 0 := by
  constructor
  · linarith
  constructor <;> linarith
end Anchor
#print axioms Anchor.split
#print axioms Anchor.endpoints
#print axioms Anchor.bound
#print axioms Anchor.varyingWeightPitfall
