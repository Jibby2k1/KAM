import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

namespace DecoderCredit

/-- Branch responsibility is a valid fraction of the standalone signal. -/
theorem bounds (native memory : ℝ) (hn : 0 ≤ native) (hm : 0 ≤ memory)
    (h : 0 < native + memory) :
    0 ≤ native / (native + memory) ∧ native / (native + memory) ≤ 1 := by
  exact ⟨div_nonneg hn h.le, (div_le_iff₀ h).2 (by linarith)⟩

/-- Holding native probability fixed, increasing the memory mass
    decreases the native responsibility. -/
theorem decreases_with_memory (native m n : ℝ) (hn : 0 ≤ native) (hmn : m ≤ n)
    (hm : 0 < native + m) (hp : 0 < native + n) :
    native / (native + n) ≤ native / (native + m) := by
  apply (div_le_div_iff₀ hp hm).2
  exact mul_le_mul_of_nonneg_left (add_le_add_left hmn native) hn

end DecoderCredit

#print axioms DecoderCredit.bounds
#print axioms DecoderCredit.decreases_with_memory
