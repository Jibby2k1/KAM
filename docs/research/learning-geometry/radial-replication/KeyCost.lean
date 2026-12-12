import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
namespace KeyCost

noncomputable def score (a b g t : ℝ) := a*t + b - g*t^2/2

theorem secondDifference (a b g : ℝ) :
    score a b g (-1) + score a b g 1 - 2*score a b g 0 = -g := by
  unfold score
  ring

theorem affineNoPeak (a b : ℝ) :
    ¬ (score a b 0 0 > score a b 0 (-1) ∧ score a b 0 0 > score a b 0 1) := by
  rintro ⟨l,r⟩
  linarith [secondDifference a b 0]

theorem fixedNoSwitch (a b c d g : ℝ)
    (peak : score a b g 0 > score a b g (-1) ∧ score a b g 0 > score a b g 1)
    (valley : score c d g 0 < score c d g (-1) ∧ score c d g 0 < score c d g 1) :
    False := by
  linarith [secondDifference a b g, secondDifference c d g, peak.1, peak.2, valley.1, valley.2]

theorem signedSwitch (g : ℝ) (h : 0 < g) :
    (score 0 0 g 0 > score 0 0 g (-1) ∧ score 0 0 g 0 > score 0 0 g 1) ∧
    (score 0 0 (-g) 0 < score 0 0 (-g) (-1) ∧ score 0 0 (-g) 0 < score 0 0 (-g) 1) := by
  unfold score
  constructor <;> constructor <;> linarith

theorem projectionAbsorbed (q k g c : ℝ) : q*k-g*(c*k) = (q-g*c)*k := by ring
end KeyCost
#print axioms KeyCost.secondDifference
#print axioms KeyCost.affineNoPeak
#print axioms KeyCost.fixedNoSwitch
#print axioms KeyCost.signedSwitch
#print axioms KeyCost.projectionAbsorbed
