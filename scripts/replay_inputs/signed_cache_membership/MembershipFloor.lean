import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

namespace MembershipFloor

/-- Rescale an off-support coordinate while preserving the relative
probabilities of all off-support coordinates. -/
noncomputable def rescaleMiss (p oldSupport newSupport : ℝ) : ℝ :=
  p * ((1-newSupport)/(1-oldSupport))

/-- A lower bound on every positive miss probability is equivalent to
one upper bound on the new cache-membership mass. -/
theorem floor_iff (p oldSupport newSupport fraction : ℝ)
    (hp : 0 < p) (hOld : oldSupport < 1) :
    fraction*p ≤ rescaleMiss p oldSupport newSupport ↔
      newSupport ≤ 1-fraction*(1-oldSupport) := by
  unfold rescaleMiss
  rw [mul_comm fraction p, mul_le_mul_iff_right₀ hp,
    le_div_iff₀ (sub_pos.mpr hOld)]
  constructor <;> intro h <;> linarith

/-- A budget in nats imposes an explicit cap on probability that can be
moved into the cached set. The bound controls worst-case miss loss. -/
theorem log_loss_bound (p oldSupport newSupport budget : ℝ)
    (hp : 0 < p) (hOld : oldSupport < 1)
    (hCap : newSupport ≤ 1-Real.exp (-budget)*(1-oldSupport)) :
    Real.log p - Real.log (rescaleMiss p oldSupport newSupport) ≤ budget := by
  have hFloor := (floor_iff p oldSupport newSupport (Real.exp (-budget)) hp hOld).mpr hCap
  have hPositive : 0 < Real.exp (-budget)*p := mul_pos (Real.exp_pos _) hp
  have hLog := Real.log_le_log hPositive hFloor
  rw [Real.log_mul (Real.exp_pos _).ne' hp.ne', Real.log_exp] at hLog
  linarith

end MembershipFloor

#print axioms MembershipFloor.floor_iff
#print axioms MembershipFloor.log_loss_bound
