import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace Redistribution
open Finset
variable {ι : Type} [Fintype ι]

theorem mass (p : ι → ℝ) (b m : ℝ) (hb : 0 < b) (s : ∑ i, p i = b) :
    ∑ i, p i * (m/b) = m := by
  rw [← sum_mul, s, mul_div_cancel₀ _ hb.ne']

theorem order (u v b m : ℝ) (hb : 0 < b) (hm : 0 < m) :
    u * (m/b) < v * (m/b) ↔ u < v :=
  ⟨fun h => lt_of_not_ge (fun k => (not_lt_of_ge (mul_le_mul_of_nonneg_right k (div_pos hm hb).le)) h),
   fun h => mul_lt_mul_of_pos_right h (div_pos hm hb)⟩

theorem loss_change (p b m : ℝ) (hp : 0 < p) (hb : 0 < b) (hm : 0 < m) :
    -Real.log (p*(m/b)) - -Real.log p = Real.log (b/m) := by
  rw [Real.log_mul hp.ne' (div_pos hm hb).ne', Real.log_div hm.ne' hb.ne',
      Real.log_div hb.ne' hm.ne']
  ring

-- Refitted probability q with byte mass c vs a correction of p.
theorem residual (p q b c m : ℝ) (hp : 0 < p) (hq : 0 < q)
    (hb : 0 < b) (hc : 0 < c) (hm : 0 < m) :
    -Real.log (p*(m/b)) - -Real.log q =
      Real.log (c/m) + (Real.log (q/c) - Real.log (p/b)) := by
  rw [Real.log_mul hp.ne' (div_pos hm hb).ne', Real.log_div hm.ne' hb.ne',
      Real.log_div hc.ne' hm.ne', Real.log_div hq.ne' hc.ne', Real.log_div hp.ne' hb.ne']
  ring

-- If the refit has lower conditional probability, it must more than
-- compensate at the group level to win on this target.
theorem threshold (p q b c m : ℝ) (hp : 0 < p)
    (hb : 0 < b) (hc : 0 < c)
    (loss : q/c ≤ p/b) (win : p * (m/b) < q) : m < c := by
  by_contra! h
  have h1 := (div_le_div_iff₀ hc hb).mp loss
  have h2 : p * m < q * b := by
    rw [← mul_div_assoc] at win
    exact (div_lt_iff₀ hb).mp win
  exact (not_lt_of_ge (h1.trans (mul_le_mul_of_nonneg_left h hp.le))) h2

end Redistribution
#print axioms Redistribution.mass
#print axioms Redistribution.order
#print axioms Redistribution.loss_change
#print axioms Redistribution.residual
#print axioms Redistribution.threshold
