import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace SelectiveWrite

def additive (w evidence : ℝ) : ℝ := w * evidence

def conditional (w evidence context : ℝ) : ℝ := w * evidence * (1 + context)

/-- Either architecture starts from exactly the underlying state when
the trainable write is zero. -/
theorem neutral_start (e context : ℝ) :
    additive 0 e = 0 ∧ conditional 0 e context = 0 := by
  simp [additive, conditional]

/-- The residual branch cannot act without evidence, even after fitting. -/
theorem no_evidence (w context : ℝ) :
    additive w 0 = 0 ∧ conditional w 0 context = 0 := by
  simp [additive, conditional]

/-- The mixed contrast cancels both single-variable effects and
isolates the coordinatewise evidence-context product. -/
theorem conditional_interaction (w e₁ e₀ h₁ h₀ : ℝ) :
    conditional w e₁ h₁ - conditional w e₁ h₀ -
      conditional w e₀ h₁ + conditional w e₀ h₀ =
        w * (e₁ - e₀) * (h₁ - h₀) := by
  unfold conditional
  ring

theorem additive_interaction (w e₁ e₀ : ℝ) :
    additive w e₁ - additive w e₁ - additive w e₀ + additive w e₀ = 0 := by
  ring

end SelectiveWrite

#print axioms SelectiveWrite.neutral_start
#print axioms SelectiveWrite.no_evidence
#print axioms SelectiveWrite.conditional_interaction
#print axioms SelectiveWrite.additive_interaction
