import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Composition
def gain (low high p : ℝ) := (1-p)*low+p*high
theorem shift (low high p q : ℝ) :
    gain low high q - gain low high p = (q-p)*(high-low) := by
  unfold gain
  ring
theorem monotone (low high p q : ℝ) (a : low < high) (b : p < q) :
    gain low high p < gain low high q := by
  have h := mul_pos (sub_pos.mpr b) (sub_pos.mpr a)
  rw [← shift] at h
  exact sub_pos.mp h
theorem split (s t a b : ℝ) :
    t*b - s*a = (t-s)*b + s*(b-a) := by ring
theorem crossover (low high p : ℝ) :
    0 < gain low high p ↔ -low < p*(high-low) := by
  unfold gain
  constructor <;> intro h <;> nlinarith
#print axioms shift
#print axioms monotone
#print axioms split
#print axioms crossover
end Composition
