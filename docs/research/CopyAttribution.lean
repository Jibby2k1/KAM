import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace CopyAttribution

/-- Average the two orders of changing population weights and cell outcomes. -/
theorem symmetric_standardization {G : Type*} (cells : Finset G)
    (p q u v : G → ℝ) :
    (∑ i ∈ cells, q i * v i) - (∑ i ∈ cells, p i * u i) =
      (∑ i ∈ cells, (q i - p i) * (u i + v i) / 2) +
      (∑ i ∈ cells, (q i + p i) * (v i - u i) / 2) := by
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- With within-class probabilities fixed, the target log-loss gain depends
only on the old and new event masses. -/
theorem fixed_conditional_gain (old new conditional : ℝ)
    (ho : 0 < old) (hn : 0 < new) (hc : 0 < conditional) :
    -Real.log (old * conditional) - (-Real.log (new * conditional)) =
      Real.log new - Real.log old := by
  rw [Real.log_mul ho.ne' hc.ne', Real.log_mul hn.ne' hc.ne']
  ring

/-- The correction can only help an observed complement token by maintaining
or increasing complement mass when within-class probabilities stay fixed. -/
theorem fixed_complement_gate (old new conditional : ℝ)
    (ho : old < 1) (hn : new < 1) (hc : 0 < conditional) :
    0 ≤ -Real.log ((1-old) * conditional) - (-Real.log ((1-new) * conditional)) ↔
      new ≤ old := by
  rw [fixed_conditional_gain (1-old) (1-new) conditional (sub_pos.mpr ho) (sub_pos.mpr hn) hc,
      sub_nonneg, Real.log_le_log_iff (sub_pos.mpr ho) (sub_pos.mpr hn)]
  exact sub_le_sub_iff_left 1

def supportUpdate {T : Type*} [DecidableEq T]
    (support : Finset T) (p r : T → ℝ) (a : ℝ) (y : T) : ℝ :=
  if y ∈ support then (1 - a) * p y + a * r y else p y

/-- A native probability outside support is independent of the edit direction
and degree of interpolation. -/
theorem untouched_complement {T : Type*} [DecidableEq T]
    (support : Finset T) (p r : T → ℝ) (a : ℝ) {y : T} (h : y ∉ support) :
    supportUpdate support p r a y = p y := by
  simp only [supportUpdate, if_neg h]

/-- Inside support, two endpoints of the same mass give the same mass at
every interpolation weight. -/
theorem fixed_support_mass {T : Type*} [DecidableEq T] (support : Finset T)
    (p r : T → ℝ) (a : ℝ) (h : ∑ y ∈ support, r y = ∑ y ∈ support, p y) :
    (∑ y ∈ support, supportUpdate support p r a y) = ∑ y ∈ support, p y := by
  calc
    (∑ y ∈ support, supportUpdate support p r a y) =
        ∑ y ∈ support, ((1 - a) * p y + a * r y) := by
      exact Finset.sum_congr rfl fun y hy => if_pos hy
    _ = (1 - a) * (∑ y ∈ support, p y) + a * (∑ y ∈ support, r y) := by
      rw [Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum]
    _ = ∑ y ∈ support, p y := by rw [h]; ring

end CopyAttribution

#print axioms CopyAttribution.symmetric_standardization
#print axioms CopyAttribution.fixed_conditional_gain
#print axioms CopyAttribution.fixed_complement_gate
#print axioms CopyAttribution.untouched_complement
#print axioms CopyAttribution.fixed_support_mass
