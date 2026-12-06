import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace ProbabilityFloorProjection

variable {ι : Type*}

noncomputable def kl (s : Finset ι) (r q : ι → ℝ) :=
  ∑ i ∈ s, r i * Real.log (r i / q i)

/-- A normalized clipped scaling is globally optimal for the log-loss
    projection onto a prescribed coordinate-wise probability floor. -/
theorem clipped_scale_minimizes_kl (s : Finset ι) (r floor candidate q : ι → ℝ)
    (lambda : ℝ) (hl : 0 < lambda)
    (hr : ∀ i ∈ s, 0 < r i) (hf : ∀ i ∈ s, 0 < floor i)
    (form : ∀ i ∈ s, q i = max (floor i) (r i / lambda))
    (feasible : ∀ i ∈ s, floor i ≤ candidate i)
    (equal_mass : (∑ i ∈ s, q i) = ∑ i ∈ s, candidate i) :
    kl s r q ≤ kl s r candidate := by
  have pointwise : ∀ i ∈ s,
      r i * Real.log (r i / q i) ≤
        r i * Real.log (r i / candidate i) + lambda * (candidate i - q i) := by
    intro i hi
    have qpos : 0 < q i := by
      rw [form i hi]
      exact lt_of_lt_of_le (hf i hi) (le_max_left _ _)
    have vpos := lt_of_lt_of_le (hf i hi) (feasible i hi)
    have logs := Real.log_le_sub_one_of_pos (div_pos vpos qpos)
    have first : r i * Real.log (r i / q i) - r i * Real.log (r i / candidate i) ≤
        (r i / q i) * (candidate i - q i) := by
      calc
        _ = r i * Real.log (candidate i / q i) := by
          rw [Real.log_div (hr i hi).ne' qpos.ne', Real.log_div (hr i hi).ne' vpos.ne',
            Real.log_div vpos.ne' qpos.ne']
          ring
        _ ≤ r i * (candidate i / q i - 1) :=
          mul_le_mul_of_nonneg_left logs (hr i hi).le
        _ = _ := by
          field_simp [qpos.ne']
    have second : (r i / q i) * (candidate i - q i) ≤ lambda * (candidate i - q i) := by
      by_cases active : r i / lambda ≤ floor i
      · have hq : q i = floor i := by rw [form i hi, max_eq_left active]
        have slope : r i / q i ≤ lambda := by
          apply (div_le_iff₀ qpos).mpr
          rw [hq, mul_comm]
          exact (div_le_iff₀ hl).mp active
        exact mul_le_mul_of_nonneg_right slope (sub_nonneg.mpr (hq ▸ feasible i hi))
      · have hq : q i = r i / lambda := by rw [form i hi, max_eq_right (le_of_lt (lt_of_not_ge active))]
        have slope : r i / q i = lambda := by
          rw [hq]
          field_simp [(hr i hi).ne', hl.ne']
        rw [slope]
    linarith
  have summed := Finset.sum_le_sum (s := s) pointwise
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib, ← equal_mass, sub_self,
    mul_zero, add_zero] at summed
  exact summed

#print axioms clipped_scale_minimizes_kl

end ProbabilityFloorProjection
