import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace OutputSupport

/-- Observed surprisal splits into the subset-membership and
    conditional-token terms. -/
theorem surprisal_split (q mass : ℝ) (hq : 0 < q) (hm : 0 < mass) :
    - Real.log q = - Real.log mass - Real.log (q / mass) := by
  rw [Real.log_div hq.ne' hm.ne']
  ring

/-- A mixture with no copied probability outside the copy support
    changes only the chance of landing outside that support. -/
theorem conditional_miss (a p outside : ℝ) (ha : 0 < a) (ho : 0 < outside) :
    (a * p) / (a * outside) = p / outside := by
  field_simp [ha.ne', ho.ne']

theorem same_unseen_conditional (a b p outside : ℝ)
    (ha : 0 < a) (hb : 0 < b) (ho : 0 < outside) :
    (a * p) / (a * outside) = (b * p) / (b * outside) := by
  rw [conditional_miss a p outside ha ho, conditional_miss b p outside hb ho]

/-- A log-odds shift changes only the membership term. The
    normalizer is common to both outcomes. -/
theorem membership_bias_shift (mass bias : ℝ) (hm : 0 < mass) (hlt : mass < 1) :
    let z := (1 - mass) + mass * Real.exp bias;
    let shiftedMass := mass * Real.exp bias / z;
    (- Real.log shiftedMass + Real.log mass = Real.log z - bias) ∧
      (- Real.log (1 - shiftedMass) + Real.log (1 - mass) = Real.log z) := by
  dsimp
  have hrest : 0 < 1 - mass := sub_pos.mpr hlt
  have hz := add_pos hrest (mul_pos hm (Real.exp_pos bias))
  constructor
  · rw [Real.log_div (mul_pos hm (Real.exp_pos bias)).ne' hz.ne',
      Real.log_mul hm.ne' (Real.exp_ne_zero bias), Real.log_exp]
    ring
  · have h : 1 - mass * Real.exp bias / (1 - mass + mass * Real.exp bias) =
        (1 - mass) / (1 - mass + mass * Real.exp bias) := by
      field_simp [hz.ne']
      ring
    rw [h, Real.log_div hrest.ne' hz.ne']
    ring

theorem membership_fisher_bound (p : ℝ) (hp : 0 ≤ p) (hq : p ≤ 1) :
    0 ≤ p * (1 - p) ∧ p * (1 - p) ≤ 1 / 4 := by
  constructor
  · exact mul_nonneg hp (sub_nonneg.mpr hq)
  · nlinarith [sq_nonneg (p - 1 / 2)]

end OutputSupport

#print axioms OutputSupport.surprisal_split
#print axioms OutputSupport.conditional_miss
#print axioms OutputSupport.same_unseen_conditional

#print axioms OutputSupport.membership_bias_shift

#print axioms OutputSupport.membership_fisher_bound
