import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace RetentionRisk

def mix (g b c : ℝ) : ℝ := (1-g)*b+g*c

/-- Backing off the conditional emission also backs off the final
    prediction, because the local prediction and gate are shared. -/
theorem backoff_commutes (g b r i a : ℝ) :
    mix g b (mix a r i) = mix a (mix g b r) (mix g b i) := by
  unfold mix
  ring

/-- A positive independent fraction guarantees at least that fraction
    of the independent arm's probability for every token. -/
theorem backoff_floor (a r i : ℝ) (ha : a ≤ 1) (hr : 0 ≤ r) :
    a*i ≤ mix a r i := by
  unfold mix
  exact le_add_of_nonneg_left (mul_nonneg (sub_nonneg.mpr ha) hr)

/-- Against the same-gate independent memory, backoff bounds the
    per-token excess loss by the negative log of its independent fraction. -/
theorem backoff_log_loss_bound (a r i : ℝ) (ha : 0 < a) (ha' : a ≤ 1)
    (hr : 0 ≤ r) (hi : 0 < i) :
    -Real.log (mix a r i) - (-Real.log i) ≤ -Real.log a := by
  have hm : Real.log (a*i) ≤ Real.log (mix a r i) :=
    Real.log_le_log (mul_pos ha hi) (backoff_floor a r i ha' hr)
  rw [Real.log_mul ha.ne' hi.ne'] at hm
  linarith

/-- Even unsoftened retention has a log-loss bound against a strictly
    positive fresh prediction when the extra gate stays below one. -/
theorem fresh_log_loss_bound (g b c : ℝ) (hg : 0 ≤ g) (hg' : g < 1)
    (hb : 0 < b) (hc : 0 ≤ c) :
    -Real.log (mix g b c) - (-Real.log b) ≤ -Real.log (1-g) := by
  have hgpos : 0 < 1-g := sub_pos.mpr hg'
  have hm : (1-g)*b ≤ mix g b c :=
    le_add_of_nonneg_right (mul_nonneg hg hc)
  have hlog := Real.log_le_log (mul_pos hgpos hb) hm
  rw [Real.log_mul hgpos.ne' hb.ne'] at hlog
  linarith

#print axioms backoff_commutes
#print axioms backoff_floor
#print axioms backoff_log_loss_bound
#print axioms fresh_log_loss_bound

end RetentionRisk
