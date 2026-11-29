import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Algebra.Module.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
### Exact overlap cost of changing an attention support

This describes changing only the selected keys. The finite, nonnegative
reference weights are held fixed and normalized separately on each support.
The result applies to exponentiated scores, and can use one combined value bound.
-/

namespace KAM.SelectionOverlap

open scoped BigOperators

variable {I : Type*} [DecidableEq I]

noncomputable def mass (support : Finset I) (weight : I → ℝ) : ℝ := ∑ i ∈ support, weight i

noncomputable def normalized (support : Finset I) (weight : I → ℝ) (i : I) : ℝ :=
  if i ∈ support then weight i / mass support weight else 0

theorem norm_weight_nonnegative (support : Finset I) (weight : I → ℝ)
    (w : ∀ i ∈ support, 0 ≤ weight i) (m : 0 < mass support weight) (i : I) :
    0 ≤ normalized support weight i := by
  unfold normalized
  split
  · exact div_nonneg (w i ‹i ∈ support›) m.le
  · rfl

theorem normalized_sum_on_superset (support all : Finset I) (weight : I → ℝ)
    (positive : 0 < mass support weight) (subset : support ⊆ all) :
    (∑ i ∈ all, normalized support weight i) = 1 := by
  classical
  have hfilter : all.filter (· ∈ support) = support := by
    ext i
    simp only [Finset.mem_filter, and_iff_right_iff_imp]
    exact fun hi => subset hi
  unfold normalized
  rw [← Finset.sum_filter, hfilter]
  simp only [div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ positive.ne'

theorem min_normalized_eq (left right : Finset I) (weight : I → ℝ)
    (nonnegative : ∀ i ∈ left ∪ right, 0 ≤ weight i)
    (hl : 0 < mass left weight) (hr : 0 < mass right weight) (i : I) :
    min (normalized left weight i) (normalized right weight i) =
      if i ∈ left ∩ right then weight i / max (mass left weight) (mass right weight) else 0 := by
  classical
  by_cases il : i ∈ left <;> by_cases ir : i ∈ right
  · have pos := nonnegative i (Finset.mem_union_left right il)
    simp only [normalized, il, ir, Finset.mem_inter, and_self, if_true]
    rcases le_total (mass left weight) (mass right weight) with lm | rm
    · rw [max_eq_right lm, min_eq_right (div_le_div_of_nonneg_left pos hl lm)]
    · rw [max_eq_left rm, min_eq_left (div_le_div_of_nonneg_left pos hr rm)]
  · have pos := nonnegative i (Finset.mem_union_left right il)
    simp [normalized, il, ir, min_eq_right (div_nonneg pos hl.le)]
  · have pos := nonnegative i (Finset.mem_union_right left ir)
    simp [normalized, il, ir, min_eq_left (div_nonneg pos hr.le)]
  · simp [normalized, il, ir]

theorem support_overlap_sum (left right : Finset I) (weight : I → ℝ)
    (nonnegative : ∀ i ∈ left ∪ right, 0 ≤ weight i)
    (hl : 0 < mass left weight) (hr : 0 < mass right weight) :
    (∑ i ∈ left ∪ right, min (normalized left weight i) (normalized right weight i)) =
      mass (left ∩ right) weight / max (mass left weight) (mass right weight) := by
  classical
  simp only [min_normalized_eq left right weight nonnegative hl hr, ← Finset.sum_filter]
  have inter_eq : (left ∪ right).filter (· ∈ left ∩ right) = left ∩ right := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_union, Finset.mem_inter]
    tauto
  rw [inter_eq]
  simp only [mass, div_eq_mul_inv, ← Finset.sum_mul]

theorem abs_sub_eq_sum_sub_twice_min (x y : ℝ) :
    |x-y| = x+y-2*min x y := by
  rcases le_total x y with ordered | ordered
  · rw [min_eq_left ordered, abs_of_nonpos (sub_nonpos.mpr ordered)]
    ring
  · rw [min_eq_right ordered, abs_of_nonneg (sub_nonneg.mpr ordered)]
    ring

/-- Total variation is one minus the shared mass divided by the larger selected mass. -/
theorem conditional_support_tv_exact (left right : Finset I) (weight : I → ℝ)
    (nonnegative : ∀ i ∈ left ∪ right, 0 ≤ weight i)
    (hl : 0 < mass left weight) (hr : 0 < mass right weight) :
    (∑ i ∈ left ∪ right, |normalized left weight i-normalized right weight i|) / 2 =
      1 - mass (left ∩ right) weight / max (mass left weight) (mass right weight) := by
  simp only [abs_sub_eq_sum_sub_twice_min]
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    normalized_sum_on_superset left (left ∪ right) weight hl Finset.subset_union_left,
    normalized_sum_on_superset right (left ∪ right) weight hr Finset.subset_union_right,
    support_overlap_sum left right weight nonnegative hl hr]
  ring

/-- Changing the selected keys perturbs the read in proportion to the lost normalized mass. -/
theorem changed_support_read_bound {V : Type*} [SeminormedAddCommGroup V] [NormedSpace ℝ V]
    (left right : Finset I) (weight : I → ℝ)
    (nonnegative : ∀ i ∈ left ∪ right, 0 ≤ weight i)
    (hl : 0 < mass left weight) (hr : 0 < mass right weight)
    (value : I → V) (radius : ℝ) (bounded : ∀ i ∈ left ∪ right, ‖value i‖ ≤ radius) :
    ‖(∑ i ∈ left ∪ right, normalized left weight i • value i) -
      (∑ i ∈ left ∪ right, normalized right weight i • value i)‖ ≤
      2 * (1-mass (left ∩ right) weight / max (mass left weight) (mass right weight)) * radius := by
  rw [← Finset.sum_sub_distrib]
  simp only [← sub_smul]
  calc
    _ ≤ ∑ i ∈ left ∪ right, ‖(normalized left weight i - normalized right weight i) • value i‖ :=
      norm_sum_le _ _
    _ ≤ ∑ i ∈ left ∪ right, |normalized left weight i-normalized right weight i| * radius := by
      apply Finset.sum_le_sum
      intro i hi
      rw [norm_smul, Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_left (bounded i hi) (abs_nonneg _)
    _ = _ := by
      rw [← Finset.sum_mul]
      congr 1
      linarith [conditional_support_tv_exact left right weight nonnegative hl hr]

end KAM.SelectionOverlap
