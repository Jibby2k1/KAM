import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
namespace Phase
noncomputable section
def forecast (s n : ℝ) := (s+1/2)/(n+1)
theorem within (s n : ℝ) (hs : 0 ≤ s) (hl : s ≤ n) :
    0 < forecast s n ∧ forecast s n < 1 := by
  have h : 0 < n+1 := by linarith
  unfold forecast
  exact ⟨div_pos (by linarith) h, (div_lt_one h).mpr (by linarith)⟩
theorem exchange (s n : ℝ) (hn : 0 ≤ n) :
    forecast s n * (1 - forecast (s+1) (n+1)) =
    (1 - forecast s n) * forecast s (n+1) := by
  have a : 0 < n+1 := by linarith
  have b : 0 < n+1+1 := by linarith
  unfold forecast
  field_simp
  ring
theorem gap (s n t m : ℝ) (hn : 0 ≤ n) (hm : 0 < m) :
    forecast s n - forecast (s+t) (n+m) =
    m/(n+m+1) * (forecast s n - t/m) := by
  have a : 0 < n+1 := by linarith
  have b : 0 < n+m+1 := by linarith
  unfold forecast
  field_simp
  ring
theorem repeatBetter (s n t m : ℝ) (hn : 0 ≤ n) (hm : 0 < m) :
    forecast (s+t) (n+m) < forecast s n ↔ t/m < forecast s n := by
  rw [← sub_pos, gap s n t m hn hm, mul_pos_iff_of_pos_left (div_pos hm (by linarith)), sub_pos]
end
end Phase
#print axioms Phase.within
#print axioms Phase.exchange
#print axioms Phase.gap
#print axioms Phase.repeatBetter
