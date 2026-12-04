import Mathlib.Topology.MetricSpace.Pseudo.Defs
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-! Stability certificates for rank-profile coordinates and strict neighborhood membership. -/

namespace KAM.ScoreNeighborhood

noncomputable def comparison (gold control : ℝ) : ℝ :=
  if control < gold then 1 else if control = gold then 1 / 2 else 0

theorem comparison_range (gold control : ℝ) :
    0 ≤ comparison gold control ∧ comparison gold control ≤ 1 := by
  unfold comparison
  split_ifs <;> constructor <;> norm_num

theorem comparison_monotone_invariant (f : ℝ → ℝ) (mono : StrictMono f)
    (gold control : ℝ) : comparison (f gold) (f control) = comparison gold control := by
  unfold comparison
  simp only [mono.lt_iff_lt, mono.injective.eq_iff]

/-- A comparison can change only inside the two-token score uncertainty band. -/
theorem comparison_stable (g c g' c' η : ℝ)
    (hg : |g' - g| ≤ η) (hc : |c' - c| ≤ η) (margin : 2 * η < |g - c|) :
    comparison g' c' = comparison g c := by
  rcases abs_le.mp hg with ⟨glo, ghi⟩
  rcases abs_le.mp hc with ⟨clo, chi⟩
  by_cases high : c < g
  · rw [abs_of_pos (sub_pos.mpr high)] at margin
    have high' : c' < g' := by linarith
    simp [comparison, high, high']
  · have low : g ≤ c := le_of_not_gt high
    rw [abs_of_nonpos (sub_nonpos.mpr low)] at margin
    have hn : 0 ≤ η := (abs_nonneg _).trans hg
    have low' : g' < c' := by linarith
    have strict : g < c := by linarith
    simp [comparison, not_lt.mpr low, not_lt.mpr low'.le, strict.ne.symm, low'.ne.symm]

noncomputable def unstable (η g c : ℝ) : ℝ :=
  if |g - c| ≤ 2 * η then 1 else 0

theorem comparison_change_bound (g c g' c' η : ℝ)
    (hg : |g' - g| ≤ η) (hc : |c' - c| ≤ η) :
    |comparison g' c' - comparison g c| ≤ unstable η g c := by
  unfold unstable
  split_ifs with band
  · obtain ⟨gl, gu⟩ := comparison_range g' c'
    obtain ⟨cl, cu⟩ := comparison_range g c
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · rw [comparison_stable _ _ _ _ _ hg hc (lt_of_not_ge band), sub_self, abs_zero]

/-- Averaging pair scores changes by no more than the fraction of ambiguous comparisons. -/
theorem auc_change_bound {I : Type*} (pairs : Finset I)
    (g c g' c' : I → ℝ) (η : ℝ)
    (hg : ∀ i ∈ pairs, |g' i - g i| ≤ η) (hc : ∀ i ∈ pairs, |c' i - c i| ≤ η) :
    |(∑ i ∈ pairs, comparison (g' i) (c' i)) / (pairs.card : ℝ) -
      (∑ i ∈ pairs, comparison (g i) (c i)) / (pairs.card : ℝ)| ≤
       (∑ i ∈ pairs, unstable η (g i) (c i)) / (pairs.card : ℝ) := by
  have point : ∀ i ∈ pairs, |comparison (g' i) (c' i) - comparison (g i) (c i)| ≤
      unstable η (g i) (c i) := by
    intro i hi
    exact comparison_change_bound _ _ _ _ _ (hg i hi) (hc i hi)
  have upper := Finset.sum_le_sum (fun i hi => (abs_le.mp (point i hi)).2)
  have lower := Finset.sum_le_sum (fun i hi => (abs_le.mp (point i hi)).1)
  rw [Finset.sum_neg_distrib] at lower
  have denominator : 0 ≤ (pairs.card : ℝ) := Nat.cast_nonneg _
  rw [← sub_div, abs_div, ← Finset.sum_sub_distrib]
  simp only [abs_of_nonneg denominator]
  exact div_le_div_of_nonneg_right (abs_le.mpr ⟨lower, upper⟩) denominator

/-- Both the anchor and the item contribute to the error of a profile distance. -/
theorem distance_change_bound {X : Type*} [PseudoMetricSpace X] (x y x' y' : X) :
    |dist x' y' - dist x y| ≤ dist x x' + dist y y' := by
  apply abs_le.mpr
  constructor
  · have h := dist_triangle4_left x' y' x y
    rw [dist_comm x' x, dist_comm y' y] at h
    linarith
  · have h := dist_triangle4_left x y x' y'
    linarith

/-- A strict distance gap above four times the per-profile perturbation
radius preserves the membership comparison for any accepted and rival item. -/
theorem strict_neighbor_survives {X : Type*} [PseudoMetricSpace X]
    (anchor winner rival anchor' winner' rival' : X) (δ : ℝ)
    (move_anchor : dist anchor anchor' ≤ δ) (move_winner : dist winner winner' ≤ δ)
    (move_rival : dist rival rival' ≤ δ)
    (margin : dist anchor winner + 4 * δ < dist anchor rival) :
    dist anchor' winner' < dist anchor' rival' := by
  have hi := (abs_le.mp (distance_change_bound anchor winner anchor' winner')).2
  have lo := (abs_le.mp (distance_change_bound anchor rival anchor' rival')).1
  linarith

end KAM.ScoreNeighborhood

#print axioms KAM.ScoreNeighborhood.comparison_monotone_invariant
#print axioms KAM.ScoreNeighborhood.comparison_stable
#print axioms KAM.ScoreNeighborhood.auc_change_bound
#print axioms KAM.ScoreNeighborhood.distance_change_bound
#print axioms KAM.ScoreNeighborhood.strict_neighbor_survives
