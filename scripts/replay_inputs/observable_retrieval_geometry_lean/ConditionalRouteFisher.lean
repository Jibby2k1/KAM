import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
For a fixed selected set, a dot-score perturbation produces a scalar direction
at each selected slot. The covariance quadratic of their categorical weights
is the directional Fisher of that conditional route. These are the exact
finite-sum identities, independent of how the selected set was chosen.
-/

namespace KAM.ConditionalRouteFisher
open scoped BigOperators

variable {Slot : Type*} [Fintype Slot]

noncomputable def centeredQuadratic (p s : Slot → ℝ) : ℝ :=
  ∑ i, p i * (s i - ∑ j, p j * s j)^2

private theorem centered_sum (p s : Slot → ℝ) (normalized : ∑ i, p i = 1) :
    ∑ i, p i * (s i - ∑ j, p j * s j) = 0 := by
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, normalized, one_mul, sub_self]

/-- Every pair of selected score changes contributes to the variance, weighted
by the product of their conditional probabilities. -/
theorem pairwise_score_difference_quadratic (p s : Slot → ℝ) (normalized : ∑ i, p i = 1) :
    centeredQuadratic p s = (∑ i, ∑ j, p i * p j * (s i - s j)^2) / 2 := by
  let a : Slot → ℝ := fun i => s i - ∑ j, p j * s j
  have sum_a : ∑ j, p j * a j = 0 := centered_sum p s normalized
  have expansion (i : Slot) :
      (∑ j, p i * p j * (s i - s j)^2) =
        p i * (a i ^ 2 + ∑ j, p j * a j ^ 2) := by
    calc
      _ = ∑ j, p i * (p j * (a i - a j)^2) := by
        apply Finset.sum_congr rfl
        intro j _
        dsimp [a]
        ring
      _ = p i * (∑ j, (a i^2 * p j + p j * a j^2 - (2 * a i) * (p j * a j))) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => congrArg (fun v => p i * v) ?_
        ring
      _ = _ := by
        simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
          normalized, sum_a, mul_one, mul_zero, sub_zero]
  unfold centeredQuadratic
  change (∑ i, p i * a i^2) = _
  simp only [expansion, mul_add, Finset.sum_add_distrib]
  rw [← Finset.sum_mul, normalized, one_mul]
  ring

/-- With positive conditional probabilities, null directions are exactly the
ones producing a common selected-score change. -/
theorem null_iff_common_selected_change (p s : Slot → ℝ)
    (normalized : ∑ i, p i = 1) (positive : ∀ i, 0 < p i) :
    centeredQuadratic p s = 0 ↔ ∀ i j, s i = s j := by
  constructor
  · intro hz
    have nonnegative : ∀ i ∈ (Finset.univ : Finset Slot),
        0 ≤ p i * (s i - ∑ j, p j * s j)^2 := by
      intro i _
      exact mul_nonneg (le_of_lt (positive i)) (sq_nonneg _)
    have term := (Finset.sum_eq_zero_iff_of_nonneg nonnegative).mp hz
    have same (i : Slot) : s i = ∑ j, p j * s j := by
      have vanish := (mul_eq_zero.mp (term i (Finset.mem_univ i))).resolve_left (ne_of_gt (positive i))
      exact sub_eq_zero.mp (pow_eq_zero vanish)
    intro i j
    exact (same i).trans (same j).symm
  · intro same
    rw [pairwise_score_difference_quadratic p s normalized]
    have difference (i j : Slot) : s i - s j = 0 := sub_eq_zero.mpr (same i j)
    simp only [difference, zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, Finset.sum_const_zero,
      zero_div]

end KAM.ConditionalRouteFisher
