import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KamGateTangent

/-- Each component contributes true-outcome probability. The gated relative gain is
bounded by the gate times the excess probability ratio. -/
theorem log_gain_le (reference memory gate : ℝ)
    (hr : 0 < reference) (hmix : 0 < (1 - gate)*reference + gate*memory) :
    Real.log ((1 - gate)*reference + gate*memory) - Real.log reference ≤
      gate*(memory/reference - 1) := by
  rw [← Real.log_div (ne_of_gt hmix) (ne_of_gt hr)]
  calc
    Real.log (((1 - gate)*reference + gate*memory)/reference) ≤
        ((1 - gate)*reference + gate*memory)/reference - 1 :=
      Real.log_le_sub_one_of_pos (div_pos hmix hr)
    _ = gate*(memory/reference - 1) := by
      rw [add_div, mul_div_assoc, mul_div_assoc, div_self (ne_of_gt hr)]
      ring

/-- A fixed nonnegative gate cannot improve empirical mean log likelihood
within a group whose weighted excess ratio is nonpositive. -/
theorem shared_gate_no_gain {ι : Type*} (s : Finset ι) (reference memory weight : ι → ℝ)
    (gate : ℝ) (hg : 0 ≤ gate)
    (hr : ∀ i ∈ s, 0 < reference i)
    (hmix : ∀ i ∈ s, 0 < (1 - gate)*reference i + gate*memory i)
    (hw : ∀ i ∈ s, 0 ≤ weight i)
    (havg : (∑ i ∈ s, weight i*(memory i/reference i - 1)) ≤ 0) :
    (∑ i ∈ s, weight i*(Real.log ((1 - gate)*reference i + gate*memory i) -
      Real.log (reference i))) ≤ 0 := by
  calc
    _ ≤ ∑ i ∈ s, gate*(weight i*(memory i/reference i - 1)) := by
      apply Finset.sum_le_sum
      intro i hi
      calc
        _ ≤ weight i*(gate*(memory i/reference i - 1)) :=
          mul_le_mul_of_nonneg_left (log_gain_le _ _ _ (hr i hi) (hmix i hi)) (hw i hi)
        _ = _ := by ring
    _ = gate*(∑ i ∈ s, weight i*(memory i/reference i - 1)) := by rw [Finset.mul_sum]
    _ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hg havg

#print axioms log_gain_le
#print axioms shared_gate_no_gain

end KamGateTangent
