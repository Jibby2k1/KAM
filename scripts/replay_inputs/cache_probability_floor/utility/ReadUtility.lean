import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

namespace ReadUtility

/-- The fixed part b contains the non-distant target score. A and C are the
target and total unnormalized weights of all distant records other than the
one varied here. The varied record's target indicator is m. -/
theorem loss_derivative (b t A C m z : ℝ)
    (hC : 0 ≤ C) (hq : b + t * ((A + m * Real.exp z) / (C + Real.exp z)) ≠ 0) :
    HasDerivAt
      (fun x => -Real.log (b + t * ((A + m * Real.exp x) / (C + Real.exp x))))
      (t * (Real.exp z / (C + Real.exp z)) *
        (((A + m * Real.exp z) / (C + Real.exp z)) - m) /
        (b + t * ((A + m * Real.exp z) / (C + Real.exp z)))) z := by
  have hD : 0 < C + Real.exp z := by linarith [Real.exp_pos z]
  have he := Real.hasDerivAt_exp z
  have hfrac := ((he.const_mul m).const_add A).div (he.const_add C) hD.ne'
  have hgrad :
      HasDerivAt (fun x => (A + m * Real.exp x) / (C + Real.exp x))
        (-(Real.exp z / (C + Real.exp z) *
          ((A + m * Real.exp z) / (C + Real.exp z) - m))) z := by
    convert hfrac using 1
    field_simp [hD.ne']; ring
  have hlog := (((hgrad.const_mul t).const_add b).log hq).neg
  convert hlog using 1
  ring

/-- If the target's own surplus grows and the other surplus falls, the
target's share of the repaired surplus can only increase. -/
theorem repaired_share_monotone (x x' o o' : ℝ)
    (hx : 0 ≤ x) (hxx : x ≤ x') (hoo : o' ≤ o) (ho' : 0 ≤ o')
    (hd : 0 < x + o) (hd' : 0 < x' + o') :
    x / (x + o) ≤ x' / (x' + o') := by
  apply (div_le_div_iff₀ hd hd').2
  have hm := mul_le_mul_of_nonneg_left hoo hx
  have hn := mul_le_mul_of_nonneg_right hxx (ho'.trans hoo)
  calc
    x * (x' + o') = x * x' + x * o' := by ring
    _ ≤ x * x' + x' * o := add_le_add_left (hm.trans hn) _
    _ = x' * (x + o) := by ring

/-- A shared shift of every record logit has zero directional derivative. -/
theorem shared_shift_zero {ι : Type*} (s : Finset ι) (w m : ι → ℝ)
    (t q : ℝ) (hw : ∑ i ∈ s, w i = 1) :
    ∑ i ∈ s, (t / q) * (w i * ((∑ j ∈ s, w j * m j) - m i)) = 0 := by
  rw [← Finset.mul_sum]
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hw, one_mul, sub_self, mul_zero]

/-- With nonzero dose and both kinds of records present, promoting a rival
increases ordinary next-byte loss. Promoting a target record decreases it. -/
theorem gradient_sign (t w T q : ℝ) (ht : 0 < t) (hw : 0 < w)
    (hT : 0 < T) (hT' : T < 1) (hq : 0 < q) :
    0 < t * w * T / q ∧ t * w * (T - 1) / q < 0 := by
  constructor
  · exact div_pos (mul_pos (mul_pos ht hw) hT) hq
  · exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (mul_pos ht hw) (sub_neg.mpr hT')) hq

end ReadUtility

#print axioms ReadUtility.loss_derivative
#print axioms ReadUtility.repaired_share_monotone
#print axioms ReadUtility.shared_shift_zero
#print axioms ReadUtility.gradient_sign
