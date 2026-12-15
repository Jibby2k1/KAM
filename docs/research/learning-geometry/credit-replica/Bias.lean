import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
namespace BiasCorrection
-- A token's pre-softmax score has a context-dependent part and a bias.
theorem fold (hidden bias shift : ℝ) :
    hidden + (bias - shift) = (hidden + bias) - shift := by ring
-- Initial and final means are taken over the same reference contexts.
theorem recoveredMean (m₀ m₁ b₀ b₁ : ℝ) :
    m₁ + (b₁ - ((m₁+b₁)-(m₀+b₀))) = m₀+b₀ := by ring
theorem excessOverBiasReset (m₀ m₁ b₀ b₁ h : ℝ) :
    h + (b₁ - ((m₁+b₁)-(m₀+b₀))) - (h+b₀) = m₀-m₁ := by ring
-- The change between contexts for a fixed pair of output scores is preserved.
theorem contrast (a b c d u v : ℝ) :
    ((a-u)-(b-v))-((c-u)-(d-v)) = (a-b)-(c-d) := by ring
#print axioms fold
#print axioms recoveredMean
#print axioms excessOverBiasReset
#print axioms contrast
end BiasCorrection
