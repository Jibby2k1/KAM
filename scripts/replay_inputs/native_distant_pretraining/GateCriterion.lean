import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace GateCriterion

/-- The likelihood gain over a baseline at a fixed gate, expressed using the
ratio of the two gold probabilities. -/
noncomputable def gain (base cache gate : ℝ) : ℝ :=
  Real.log (((1-gate)*base + gate*cache) / base)

theorem scalar_upper_bound (base cache gate : ℝ) (hp : 0 < base)
    (hc : 0 ≤ cache) (hg0 : 0 ≤ gate) (hg1 : gate < 1) :
    gain base cache gate ≤ gate*(cache/base-1) := by
  have h : 0 < ((1-gate)*base + gate*cache) / base := by
    apply div_pos _ hp
    have hbase : 0 < (1-gate)*base := mul_pos (sub_pos.mpr hg1) hp
    exact add_pos_of_pos_of_nonneg hbase (mul_nonneg hg0 hc)
  have algebra : ((1-gate)*base + gate*cache)/base - 1 = gate*(cache/base-1) := by
    field_simp [hp.ne']
    ring
  unfold gain
  rw [← algebra]
  exact Real.log_le_sub_one_of_pos h

/-- A nonpositive weighted mean relative cache advantage rules out a positive
gain from every constant nonnegative gate on this finite panel. This permits
arbitrary nonnegative weights, including document-balancing weights. -/
theorem constant_gate_obstruction {ι : Type*} (s : Finset ι)
    (base cache weight : ι → ℝ) (gate : ℝ) (hg0 : 0 ≤ gate) (hg1 : gate < 1)
    (hb : ∀ i ∈ s, 0 < base i) (hc : ∀ i ∈ s, 0 ≤ cache i)
    (hw : ∀ i ∈ s, 0 ≤ weight i)
    (advantage : ∑ i ∈ s, weight i * (cache i/base i-1) ≤ 0) :
    ∑ i ∈ s, weight i * gain (base i) (cache i) gate ≤ 0 := by
  calc
    _ ≤ ∑ i ∈ s, weight i * (gate*(cache i/base i-1)) := by
      exact Finset.sum_le_sum (fun i hi =>
        mul_le_mul_of_nonneg_left (scalar_upper_bound _ _ _ (hb i hi) (hc i hi) hg0 hg1) (hw i hi))
    _ = gate * (∑ i ∈ s, weight i * (cache i/base i-1)) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun _ _ => by ring)
    _ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hg0 advantage

end GateCriterion

#print axioms GateCriterion.scalar_upper_bound
#print axioms GateCriterion.constant_gate_obstruction
