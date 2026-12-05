import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace HiddenAuditor

noncomputable def observed (e r : ℝ) : ℝ := (1 - e) * r + e * (1 - r)

theorem single_audit_alias :
    observed (1 / 10) (3 / 4) = observed (1 / 4) (9 / 10) := by
  norm_num [observed]

noncomputable def agreement (e : ℝ) : ℝ := (1 - e)^2 + e^2

theorem two_audit_agreement (e r : ℝ) :
    r * ((1 - e)^2 + e^2) + (1 - r) * ((1 - e)^2 + e^2) = agreement e := by
  unfold agreement
  ring

theorem strictly_decreasing_below_chance {e₁ e₂ : ℝ} (ordered : e₁ < e₂)
    (informative : e₂ ≤ 1 / 2) : agreement e₂ < agreement e₁ := by
  have pos : 0 < 2 * (e₂ - e₁) * (1 - e₁ - e₂) :=
    mul_pos (mul_pos (by norm_num) (by linarith)) (by linarith)
  calc
    agreement e₂ < agreement e₂ + 2 * (e₂ - e₁) * (1 - e₁ - e₂) := by linarith
    _ = agreement e₁ := by unfold agreement; ring

noncomputable def correlatedAgreement (copy e : ℝ) : ℝ :=
  copy + (1 - copy) * agreement e

theorem correlated_alias :
    correlatedAgreement 0 (1 / 10) = correlatedAgreement (13 / 25) (1 / 4) := by
  norm_num [correlatedAgreement, agreement]

end HiddenAuditor

#print axioms HiddenAuditor.single_audit_alias
#print axioms HiddenAuditor.two_audit_agreement
#print axioms HiddenAuditor.strictly_decreasing_below_chance

#print axioms HiddenAuditor.correlated_alias
