import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace ConditionalRetentionKL

/-- A finite positive joint distribution decomposes predictive KL into
class-mass KL and conditional KL weighted by the old class masses.
Support and normalization are fixed within each conditional sum. -/
theorem chain_rule {C Y : Type*} (classes : Finset C) (ys : C → Finset Y)
    (p q : C → ℝ) (u v : C → Y → ℝ)
    (hp : ∀ c ∈ classes, 0 < p c) (hq : ∀ c ∈ classes, 0 < q c)
    (hu : ∀ c ∈ classes, ∀ y ∈ ys c, 0 < u c y)
    (hv : ∀ c ∈ classes, ∀ y ∈ ys c, 0 < v c y)
    (normalize : ∀ c ∈ classes, ∑ y ∈ ys c, u c y = 1) :
    (∑ c ∈ classes, ∑ y ∈ ys c,
      p c * u c y * Real.log ((p c * u c y) / (q c * v c y))) =
    (∑ c ∈ classes, p c * Real.log (p c / q c)) +
    (∑ c ∈ classes, p c * ∑ y ∈ ys c, u c y * Real.log (u c y / v c y)) := by
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro c hc
  calc
    _ = ∑ y ∈ ys c,
        ((p c * Real.log (p c / q c)) * u c y +
          p c * (u c y * Real.log (u c y / v c y))) := by
      apply Finset.sum_congr rfl
      intro y hy
      rw [show (p c * u c y) / (q c * v c y) =
            (p c / q c) * (u c y / v c y) by
          field_simp [(hq c hc).ne', (hv c hc y hy).ne']]
      rw [Real.log_mul (div_pos (hp c hc) (hq c hc)).ne'
        (div_pos (hu c hc y hy) (hv c hc y hy)).ne']
      ring
    _ = _ := by
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, normalize c hc, mul_one]

/-- If every copy-miss token gets the same multiplier, conditioning on a
miss cancels that multiplier. This covers both mixture and membership
calibration on the complement of copy support. -/
theorem scaled_conditional (nativeToken nativeMass scale : ℝ)
    (hm : nativeMass ≠ 0) (hs : scale ≠ 0) :
    (scale * nativeToken) / (scale * nativeMass) = nativeToken / nativeMass := by
  field_simp

/-- Token log-loss on that complement splits into its mass loss and the
shared conditional token loss. -/
theorem complement_log_loss (nativeToken nativeMass scale : ℝ)
    (ht : 0 < nativeToken) (hm : 0 < nativeMass) (hs : 0 < scale) :
    -Real.log (scale * nativeToken) =
      -Real.log (scale * nativeMass) - Real.log (nativeToken / nativeMass) := by
  rw [Real.log_mul hs.ne' ht.ne', Real.log_mul hs.ne' hm.ne', Real.log_div ht.ne' hm.ne']
  ring

end ConditionalRetentionKL

#print axioms ConditionalRetentionKL.chain_rule
#print axioms ConditionalRetentionKL.scaled_conditional
#print axioms ConditionalRetentionKL.complement_log_loss
