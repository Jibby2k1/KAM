import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace GateAddressCredit

/-- True-target mixture probability with a fixed lexical probability. -/
def mix (lex gate geo : ℝ) : ℝ := (1 - gate) * lex + gate * geo

/-- Cross products of the four interventions identify exactly the gate–address interaction. -/
theorem interaction_det (lex g₀ g₁ v₀ v₁ : ℝ) :
    mix lex g₁ v₁ * mix lex g₀ v₀ - mix lex g₁ v₀ * mix lex g₀ v₁ =
      lex * (g₁ - g₀) * (v₁ - v₀) := by
  unfold mix
  ring

/-- With positive probabilities, opening the gate amplifies an improvement to the geometric branch
    in log likelihood, even if both geometric probabilities are below the lexical probability. -/
theorem log_improvement_increases_with_gate (lex g₀ g₁ v₀ v₁ : ℝ)
    (hlex : 0 < lex) (hg : g₀ < g₁) (hv : v₀ < v₁)
    (h00 : 0 < mix lex g₀ v₀) (h10 : 0 < mix lex g₁ v₀)
    (h01 : 0 < mix lex g₀ v₁) (h11 : 0 < mix lex g₁ v₁) :
    Real.log (mix lex g₀ v₁) - Real.log (mix lex g₀ v₀) <
      Real.log (mix lex g₁ v₁) - Real.log (mix lex g₁ v₀) := by
  have hprod : mix lex g₁ v₀ * mix lex g₀ v₁ < mix lex g₁ v₁ * mix lex g₀ v₀ := by
    apply sub_pos.mp
    rw [interaction_det]
    exact mul_pos (mul_pos hlex (sub_pos.mpr hg)) (sub_pos.mpr hv)
  have hlog := Real.log_lt_log (mul_pos h10 h01) hprod
  rw [Real.log_mul h10.ne' h01.ne', Real.log_mul h11.ne' h00.ne'] at hlog
  linarith

/-- A difference of three coordinates has an exact allocation after averaging the six change orders. -/
theorem three_factor_order_average (f₀₀₀ f₀₀₁ f₀₁₀ f₀₁₁ f₁₀₀ f₁₀₁ f₁₁₀ f₁₁₁ : ℝ) :
    ((2 * (f₁₀₀ - f₀₀₀) + (f₁₀₁ - f₀₀₁) + (f₁₁₀ - f₀₁₀) +
        2 * (f₁₁₁ - f₀₁₁)) +
      (2 * (f₀₁₀ - f₀₀₀) + (f₀₁₁ - f₀₀₁) + (f₁₁₀ - f₁₀₀) +
        2 * (f₁₁₁ - f₁₀₁)) +
      (2 * (f₀₀₁ - f₀₀₀) + (f₀₁₁ - f₀₁₀) + (f₁₀₁ - f₁₀₀) +
        2 * (f₁₁₁ - f₁₁₀))) / 6 = f₁₁₁ - f₀₀₀ := by
  ring

#print axioms interaction_det
#print axioms log_improvement_increases_with_gate
#print axioms three_factor_order_average

end GateAddressCredit
