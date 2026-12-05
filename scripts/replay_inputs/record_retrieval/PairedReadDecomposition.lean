import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace PairedReadDecomposition

/-- A scalar affine read after a mixture of two learned payloads. For the
positive-label world, r is the routing mass on the correct payload. -/
theorem aligned_positive (m₀ m₁ r : ℝ) :
    (1-r)*m₀+r*m₁ = (m₀+m₁)/2 + ((m₁-m₀)/2)*(2*r-1) := by
  ring

/-- The counterpart world reverses both payload identity and target sign. -/
theorem aligned_negative (m₀ m₁ r : ℝ) :
    -(r*m₀+(1-r)*m₁) = -(m₀+m₁)/2 + ((m₁-m₀)/2)*(2*r-1) := by
  ring

/-- Both complementary worlds have strictly correct choices exactly if the
signed routed signal defeats the absolute class bias. -/
theorem paired_strict_iff (center signal : ℝ) :
    (0 < signal + center ∧ 0 < signal - center) ↔ |center| < signal := by
  rw [abs_lt]
  constructor <;> intro h <;> constructor <;> linarith [h.1,h.2]

theorem paired_read_strict_iff (m₀ m₁ r : ℝ) :
    (0 < ((1-r)*m₀+r*m₁) ∧ 0 < -(r*m₀+(1-r)*m₁)) ↔
      |(m₀+m₁)/2| < ((m₁-m₀)/2)*(2*r-1) := by
  rw [aligned_positive, aligned_negative]
  have reorder : (m₀ + m₁) / 2 + (m₁ - m₀) / 2 * (2*r-1) =
      (m₁ - m₀) / 2 * (2*r-1) + (m₀ + m₁) / 2 := by ring
  have reorder' : -(m₀ + m₁) / 2 + (m₁ - m₀) / 2 * (2*r-1) =
      (m₁ - m₀) / 2 * (2*r-1) - (m₀ + m₁) / 2 := by ring
  rw [reorder,reorder']
  exact paired_strict_iff _ _

#print axioms aligned_positive
#print axioms aligned_negative
#print axioms paired_strict_iff
#print axioms paired_read_strict_iff

end PairedReadDecomposition
