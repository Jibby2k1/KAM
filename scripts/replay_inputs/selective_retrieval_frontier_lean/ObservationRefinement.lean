import SelectiveRetrievalFrontier
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A finite Bayes address envelope and an exact loss from observation coarsening. -/

namespace KAM.ObservationRefinement

open scoped BigOperators

variable {ι κ ω : Type*} [Fintype ι] [Fintype κ]

def deterministicSuccess (w : ι → ℝ) (posterior : ι → κ → ℝ) (action : ι → κ) : ℝ :=
  ∑ i, w i * posterior i (action i)

def randomizedSuccess (w : ι → ℝ) (posterior choice : ι → κ → ℝ) : ℝ :=
  ∑ i, w i * (∑ j, posterior i j * choice i j)

theorem posterior_mix_at_most_local_winner (p q : κ → ℝ) (winner : κ)
    (hp : ∀ j, p j ≤ p winner) (hq : ∀ j, 0 ≤ q j) (h₁ : ∑ j, q j = 1) :
    ∑ j, p j * q j ≤ p winner := by
  calc
    ∑ j, p j * q j ≤ ∑ j, p winner * q j :=
      Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (hp j) (hq j)
    _ = p winner := by rw [← Finset.mul_sum, h₁, mul_one]

theorem randomized_selector_cannot_exceed_fiber_envelope
    (w : ι → ℝ) (p q : ι → κ → ℝ) (f : ι → κ)
    (hw : ∀ i, 0 ≤ w i) (hp : ∀ i j, p i j ≤ p i (f i))
    (hq : ∀ i j, 0 ≤ q i j) (h₁ : ∀ i, ∑ j, q i j = 1) :
    randomizedSuccess w p q ≤ deterministicSuccess w p f := by
  exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
    (posterior_mix_at_most_local_winner (p i) (q i) (f i) (hp i) (hq i) (h₁ i)) (hw i)

omit [Fintype κ] in
theorem exact_refinement_gap (w : ι → ℝ) (p : ι → κ → ℝ) (f : ι → κ)
    (coarsen : ι → ω) (c : ω → κ) :
    deterministicSuccess w p f - deterministicSuccess w p (c ∘ coarsen) =
      ∑ i, w i * (p i (f i) - p i (c (coarsen i))) := by
  unfold deterministicSuccess
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Function.comp_apply]
  ring

omit [Fintype κ] in
theorem refinement_cannot_lose_correct_mass (w : ι → ℝ) (p : ι → κ → ℝ) (f : ι → κ)
    (coarsen : ι → ω) (c : ω → κ) (hw : ∀ i, 0 ≤ w i)
    (hp : ∀ i j, p i j ≤ p i (f i)) :
    deterministicSuccess w p (c ∘ coarsen) ≤ deterministicSuccess w p f := by
  exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hp i _) (hw i)

omit [Fintype κ] in
theorem refinement_ties_iff_coarse_action_also_maximizes_every_positive_fiber
    (w : ι → ℝ) (p : ι → κ → ℝ) (f : ι → κ) (coarsen : ι → ω) (c : ω → κ)
    (hw : ∀ i, 0 ≤ w i) (hp : ∀ i j, p i j ≤ p i (f i)) :
    deterministicSuccess w p f = deterministicSuccess w p (c ∘ coarsen) ↔
      ∀ i, 0 < w i → p i (f i) = p i (c (coarsen i)) := by
  rw [← sub_eq_zero, exact_refinement_gap]
  have hnn : ∀ i, 0 ≤ w i * (p i (f i) - p i (c (coarsen i))) :=
    fun i => mul_nonneg (hw i) (sub_nonneg.mpr (hp i _))
  constructor
  · intro h i hi
    have hz := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hnn j)).mp h i (Finset.mem_univ i)
    rcases mul_eq_zero.mp hz with hm | hm
    · exact False.elim (hi.ne' hm)
    · exact sub_eq_zero.mp hm
  · intro h
    apply Finset.sum_eq_zero
    intro i _
    by_cases hi : 0 < w i
    · rw [h i hi, sub_self, mul_zero]
    · rw [le_antisymm (le_of_not_gt hi) (hw i), zero_mul]

def acceptedRandomizedSuccess (w accept : ι → ℝ) (p q : ι → κ → ℝ) : ℝ :=
  ∑ i, w i * accept i * (∑ j, p i j * q i j)

theorem selective_randomized_priced_bound
    (w accept : ι → ℝ) (p q : ι → κ → ℝ) (winner : ι → κ) (t : ℝ)
    (hw : ∀ i, 0 ≤ w i) (ha₀ : ∀ i, 0 ≤ accept i) (ha₁ : ∀ i, accept i ≤ 1)
    (hp : ∀ i j, p i j ≤ p i (winner i))
    (hq : ∀ i j, 0 ≤ q i j) (h₁ : ∀ i, ∑ j, q i j = 1) :
    acceptedRandomizedSuccess w accept p q - t * SelectiveRetrievalFrontier.coverage w accept
      ≤ SelectiveRetrievalFrontier.residual w (fun i => p i (winner i)) t := by
  let purity := fun i => p i (winner i)
  have ht : acceptedRandomizedSuccess w accept p q ≤
      SelectiveRetrievalFrontier.success w purity accept := by
    apply Finset.sum_le_sum
    intro i _
    calc
      w i * accept i * (∑ j, p i j * q i j) ≤ w i * accept i * purity i :=
        mul_le_mul_of_nonneg_left (posterior_mix_at_most_local_winner (p i) (q i)
          (winner i) (hp i) (hq i) (h₁ i)) (mul_nonneg (hw i) (ha₀ i))
      _ = w i * purity i * accept i := by ring
  exact (sub_le_sub_right ht _).trans (SelectiveRetrievalFrontier.priced_upper
    w purity accept t hw ha₀ ha₁)

end KAM.ObservationRefinement
