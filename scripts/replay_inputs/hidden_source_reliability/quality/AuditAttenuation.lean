import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace AuditAttenuation

noncomputable def reportedMatch (e r : ℝ) : ℝ := (1 - e) * r + e * (1 - r)

theorem known_error (e r : ℝ) : reportedMatch e r = e + (1 - 2 * e) * r := by
  unfold reportedMatch
  ring

theorem attenuation (e r₀ r₁ : ℝ) :
    reportedMatch e r₁ - reportedMatch e r₀ = (1 - 2 * e) * (r₁ - r₀) := by
  rw [known_error, known_error]
  ring

theorem chance_channel (r : ℝ) : reportedMatch (1 / 2) r = 1 / 2 := by
  rw [known_error]
  ring

end AuditAttenuation

#print axioms AuditAttenuation.known_error
#print axioms AuditAttenuation.attenuation
#print axioms AuditAttenuation.chance_channel
