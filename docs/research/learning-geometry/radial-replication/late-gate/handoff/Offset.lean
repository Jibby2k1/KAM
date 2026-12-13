import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Offset
noncomputable section

-- A single component of the offset gradient on a two-site batch, up to averaging.
def update (a b x y : ℝ) := a*x+b*y

theorem discrepancy (a b x y : ℝ) :
    update 1 0 x y - update a b x y = (1-a)*x-b*y := by
  unfold update
  ring

theorem squared_bound (a b x y : ℝ) :
    (update 1 0 x y - update a b x y)^2 ≤
    ((1-a)^2 + b^2)*(x^2+y^2) := by
  rw [discrepancy]
  nlinarith only [sq_nonneg ((1-a)*y+b*x)]

theorem exact_classifier_zero_update (e : ℝ) (h : 0 < e) (h' : e < 1/2) :
    1/2 < 1-e ∧ e < 1/2 ∧
    update (1-e) e e (e-1) = 0 ∧ 0 < update 1 0 e (e-1) := by
  unfold update
  exact ⟨by linarith, h', by ring, by linarith⟩

theorem sign_reversal (e : ℝ) (h : 0 < e) (h' : e < 1/2) :
    1/2 < 1-e ∧ e < 1/2 ∧
    update (1-e) e e (-1) < 0 ∧ 0 < update 1 0 e (-1) := by
  unfold update
  exact ⟨by linarith, h', by nlinarith [sq_pos_of_pos h], by linarith⟩

#print axioms discrepancy
#print axioms squared_bound
#print axioms exact_classifier_zero_update
#print axioms sign_reversal
end
end Offset
