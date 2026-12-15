import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Split
open Real
-- normalized conditional distributions over two disjoint vocabularies
theorem normalize {I J : Type} [Fintype I] [Fintype J] (p : I → ℝ) (q : J → ℝ)
    (hp : ∑ i, p i = 1) (hq : ∑ j, q j = 1) (u : ℝ) :
    (∑ i, u * p i) + (∑ j, (1-u) * q j) = 1 := by
  rw [← Finset.mul_sum, ← Finset.mul_sum, hp, hq]
  ring

-- Proper positive class probabilities and positive conditional scores.
theorem massGain (a b r : ℝ) (ha : 0 < a) (hb : 0 < b) (hr : 0 < r) :
    -log (b*r) - -log (a*r) = log a - log b := by
  rw [log_mul hb.ne' hr.ne', log_mul ha.ne' hr.ne']
  ring

theorem conditionalGain (a p q : ℝ) (ha : 0 < a) (hp : 0 < p) (hq : 0 < q) :
    -log (a*q) - -log (a*p) = log p - log q := by
  rw [log_mul ha.ne' hp.ne', log_mul ha.ne' hq.ne']
  ring

-- A hybrid with A's class score and B's conditional can beat both in mean.
theorem hybrid (a b c d : ℝ) :
    (a+d < a+c ∧ a+d < b+d) ↔ (d < c ∧ a < b) := by
  constructor <;> rintro ⟨h,k⟩ <;> constructor <;> linarith
end Split
#print axioms Split.normalize
#print axioms Split.massGain
#print axioms Split.conditionalGain
#print axioms Split.hybrid
