import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace LogitWriteGeometry
variable {ι : Type*}

/-- Exact teacher-relative loss reduction for logit tilting, for any
    normalized positive finite teacher and positive common normalizer. -/
theorem teacher_kl_reduction (s : Finset ι) (p r u q : ι → ℝ) (normalizer : ℝ)
    (hp : ∀ i ∈ s, 0 < p i) (hr : ∀ i ∈ s, 0 < r i)
    (hN : 0 < normalizer) (hm : ∑ i ∈ s, r i = 1)
    (form : ∀ i ∈ s, q i = p i * Real.exp (u i) / normalizer) :
    (∑ i ∈ s, r i * Real.log (r i / p i)) -
      (∑ i ∈ s, r i * Real.log (r i / q i)) =
      (∑ i ∈ s, r i * u i) - Real.log normalizer := by
  have log_eq : ∀ i ∈ s, Real.log (q i) = Real.log (p i) + u i - Real.log normalizer := by
    intro i hi
    rw [form i hi, Real.log_div (mul_pos (hp i hi) (Real.exp_pos _)).ne' hN.ne',
      Real.log_mul (hp i hi).ne' (Real.exp_pos _).ne', Real.log_exp]
  rw [← Finset.sum_sub_distrib]
  calc
    _ = ∑ i ∈ s, (r i * u i - r i * Real.log normalizer) := by
      apply Finset.sum_congr rfl
      intro i hi
      have hq : 0 < q i := by
        rw [form i hi]
        exact div_pos (mul_pos (hp i hi) (Real.exp_pos _)) hN
      rw [Real.log_div (hr i hi).ne' (hp i hi).ne',
        Real.log_div (hr i hi).ne' hq.ne', log_eq i hi]
      ring
    _ = _ := by rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hm, one_mul]

/-- The local categorical quadratic form is a weighted variance. -/
theorem diagonal_minus_square (s : Finset ι) (p v : ι → ℝ)
    (hm : ∑ i ∈ s, p i = 1) :
    (∑ i ∈ s, p i * v i^2) - (∑ i ∈ s, p i*v i)^2 =
      ∑ i ∈ s, p i * (v i - (∑ j ∈ s, p j*v j))^2 := by
  let m := ∑ j ∈ s, p j*v j
  change (∑ i ∈ s, p i * v i^2) - m^2 = ∑ i ∈ s, p i * (v i - m)^2
  have h : (∑ i ∈ s, p i * (v i - m)^2) =
      ∑ i ∈ s, (p i * v i^2 - (p i * v i) * (2*m) + p i * m^2) := by
    apply Finset.sum_congr rfl
    intro i hi
    ring
  rw [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul, hm, one_mul]
  change (∑ i ∈ s, p i * v i^2) - m^2 = (∑ i ∈ s, p i * v i^2) - m * (2*m) + m^2
  ring

#print axioms teacher_kl_reduction
#print axioms diagonal_minus_square

end LogitWriteGeometry
