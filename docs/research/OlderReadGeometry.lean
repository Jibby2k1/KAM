import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace OlderReadGeometry

variable {ι : Type*} [Fintype ι]

def gap (q w gain : ι → ℝ) (activation : ℝ → ℝ) : ℝ :=
  ∑ i, q i * (1 + gain i * activation (q i)) * w i

/-- Both gates start at the baseline score when their common gain is zero. -/
theorem zero_gain (q w : ι → ℝ) (f : ℝ → ℝ) :
    gap q w (fun _ => 0) f = ∑ i, q i * w i := by
  simp [gap]

/-- A linear rescaling gives opposite score gaps on opposite queries. -/
theorem linear_mirror (q w gain : ι → ℝ) :
    gap (fun i => -q i) w gain (fun _ => 1) =
      -gap q w gain (fun _ => 1) := by
  unfold gap
  rw [← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- With any odd activation, the score-gap midpoint is the even correction.
The weight vector may encode the metric-weighted difference of two keys. -/
theorem nonlinear_mirror (q w gain : ι → ℝ) (f : ℝ → ℝ)
    (odd : ∀ x, f (-x) = -f x) :
    gap q w gain f + gap (fun i => -q i) w gain f =
      ∑ i, 2 * q i * gain i * f (q i) * w i := by
  unfold gap
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [odd]
  ring

/-- A score correction smaller than half a cross-cutoff margin in each
coordinate cannot change the pairwise order across that cutoff. -/
theorem cutoff_stable (kept dropped kept' dropped' ε : ℝ)
    (margin : 2 * ε < kept - dropped)
    (keptBound : |kept' - kept| ≤ ε)
    (droppedBound : |dropped' - dropped| ≤ ε) :
    dropped' < kept' := by
  have lower := (abs_le.mp keptBound).1
  have upper := (abs_le.mp droppedBound).2
  linarith

#print axioms zero_gain
#print axioms linear_mirror
#print axioms nonlinear_mirror
#print axioms cutoff_stable

end OlderReadGeometry
