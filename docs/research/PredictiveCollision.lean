import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace PredictiveCollision

/-- When two latent routes emit the same token, the loss of Fisher
    curvature equals the squared discrepancy between their relative
    changes, with their probabilities as weights. -/
theorem collision_gap (a b u v : ℝ) (ha : 0 < a) (hb : 0 < b) :
    u ^ 2 / a + v ^ 2 / b - (u + v) ^ 2 / (a + b) =
    (b * u - a * v) ^ 2 / (a * b * (a + b)) := by
  have hab : 0 < a + b := add_pos ha hb
  field_simp [ha.ne', hb.ne', hab.ne']
  ring

theorem collision_contracts (a b u v : ℝ) (ha : 0 < a) (hb : 0 < b) :
    (u + v) ^ 2 / (a + b) ≤ u ^ 2 / a + v ^ 2 / b := by
  have nonneg : 0 ≤ (b * u - a * v) ^ 2 / (a * b * (a + b)) := by positivity
  rw [← collision_gap a b u v ha hb] at nonneg
  linarith

theorem same_relative_change (a b u v : ℝ) (ha : 0 < a) (hb : 0 < b) :
    (u + v) ^ 2 / (a + b) = u ^ 2 / a + v ^ 2 / b ↔ b * u = a * v := by
  constructor
  · intro h
    have hz : (b * u - a * v) ^ 2 / (a * b * (a + b)) = 0 := by
      rw [← collision_gap a b u v ha hb, h, sub_self]
    have hd : a * b * (a + b) ≠ 0 := by positivity
    rcases div_eq_zero_iff.mp hz with hz | hz
    · have hzero : b * u - a * v = 0 := by simpa using hz
      exact sub_eq_zero.mp hzero
    · exact (hd hz).elim
  · intro h
    have h0 := collision_gap a b u v ha hb
    rw [h, sub_self, zero_pow (by decide : (2 : ℕ) ≠ 0), zero_div] at h0
    exact (sub_eq_zero.mp h0).symm

end PredictiveCollision

#print axioms PredictiveCollision.collision_gap
#print axioms PredictiveCollision.collision_contracts
#print axioms PredictiveCollision.same_relative_change
