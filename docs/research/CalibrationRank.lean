import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Max
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
### Finite rank calibration under a uniform held-out index

Scores compare the same statistic across a finite collection. The data-generating
assumption needed for a split-conformal interpretation is a uniformly assigned
holdout index once the unordered scores and a distinct tie order are fixed.
-/

namespace KAM.CalibrationRank

def greater {I S : Type*} [LinearOrder S] (sample : Finset I) (score : I → S) (i : I) : Finset I :=
  sample.filter fun j => score i < score j

def rank {I S : Type*} [LinearOrder S] (sample : Finset I) (score : I → S) (i : I) : ℕ :=
  (greater sample score i).card

/-- The descending rank never counts the held-out item itself. -/
theorem holdout_erasure_preserves_rank {I S : Type*} [DecidableEq I] [LinearOrder S]
    (sample : Finset I) (score : I → S) (i : I) : rank (sample.erase i) score i = rank sample score i := by
  have eq : greater (sample.erase i) score i = greater sample score i := by
    ext j
    simp only [greater, Finset.mem_filter, Finset.mem_erase]
    constructor
    · exact fun h => ⟨h.1.2, h.2⟩
    · intro h
      refine ⟨⟨?_, h.1⟩, h.2⟩
      rintro rfl
      exact (lt_irrefl _) h.2
  simp only [rank, eq]

theorem rank_strictly_decreases {I S : Type*} [LinearOrder S]
    {sample : Finset I} {score : I → S} {i j : I} (inSample : j ∈ sample)
    (higher : score i < score j) : rank sample score j < rank sample score i := by
  unfold rank
  apply Finset.card_lt_card
  apply Finset.ssubset_iff_subset_ne.mpr
  constructor
  · intro x hx
    obtain ⟨member, above⟩ := Finset.mem_filter.mp hx
    exact Finset.mem_filter.mpr ⟨member, higher.trans above⟩
  · intro equal
    have member : j ∈ greater sample score i := Finset.mem_filter.mpr ⟨inSample, higher⟩
    have impossible : j ∈ greater sample score j := equal.symm ▸ member
    exact (lt_irrefl _) (Finset.mem_filter.mp impossible).2

theorem descending_rank_injective {I S : Type*} [LinearOrder S]
    (sample : Finset I) (score : I → S) (distinct : Set.InjOn score sample) :
    Set.InjOn (rank sample score) sample := by
  intro i hi j hj equal
  rcases lt_trichotomy (score i) (score j) with lower | same | higher
  · exact False.elim ((ne_of_lt (rank_strictly_decreases hj lower)) equal.symm)
  · exact distinct hi hj same
  · exact False.elim ((ne_of_lt (rank_strictly_decreases hi higher)) equal)

/-- At most k of the held-out choices lie above all but k-1 calibration scores. -/
theorem extreme_holdouts_at_most {I S : Type*} [LinearOrder S]
    (sample : Finset I) (score : I → S) (distinct : Set.InjOn score sample) (cutoff : ℕ) :
    (sample.filter fun i => rank sample score i < cutoff).card ≤ cutoff := by
  have count : (sample.filter fun i => rank sample score i < cutoff).card ≤ (Finset.range cutoff).card := by
    apply Finset.card_le_card_of_injOn (rank sample score)
    · intro i hi
      exact Finset.mem_range.mpr (Finset.mem_filter.mp hi).2
    · intro i hi j hj eq
      exact descending_rank_injective sample score distinct (Finset.mem_filter.mp hi).1 (Finset.mem_filter.mp hj).1 eq
  simpa using count

/-- With a uniform exchangeable holdout assignment, the fraction beyond a
    distinct-score rank threshold is at most cutoff / sample size. -/
theorem uniform_holdout_exceedance_bound {I S : Type*} [DecidableEq I] [LinearOrder S]
    (sample : Finset I) (score : I → S) (distinct : Set.InjOn score sample) (cutoff : ℕ) :
    ((sample.filter fun i => rank (sample.erase i) score i < cutoff).card : ℝ) / sample.card ≤
      (cutoff : ℝ) / sample.card := by
  simp only [holdout_erasure_preserves_rank]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast extreme_holdouts_at_most sample score distinct cutoff

/-- A one-sided erosion bound suffices to preserve the selected direction. -/
theorem signed_drift_preserves_margin (direction near far bound : ℝ)
    (accept : bound < direction * near) (erosion : direction * (near - far) ≤ bound) :
    0 < direction * far := by
  rw [mul_sub] at erosion
  linarith

section WeakRank

/-- Count all greater or tied scores, including the item itself when present. -/
def weakRank {I S : Type*} [LinearOrder S] (sample : Finset I) (score : I → S) (i : I) : ℕ :=
  (sample.filter fun j => score i ≤ score j).card

/-- Dropping the test item reduces its weak rank by one. -/
theorem weak_rank_erase_add_one {I S : Type*} [DecidableEq I] [LinearOrder S]
    (sample : Finset I) (score : I → S) (i : I) (member : i ∈ sample) :
    weakRank (sample.erase i) score i + 1 = weakRank sample score i := by
  unfold weakRank
  have setEq : (sample.erase i).filter (fun j => score i ≤ score j) =
      (sample.filter (fun j => score i ≤ score j)).erase i := by
    ext j
    simp only [Finset.mem_erase, Finset.mem_filter]
    tauto
  rw [setEq]
  apply Finset.card_erase_add_one
  simp [member]

/-- The worst within-tie rank gives a conservative finite count without a distinct-score premise. -/
theorem weak_rank_extremes_at_most {I S : Type*} [LinearOrder S]
    (sample : Finset I) (score : I → S) (cutoff : ℕ) :
    (sample.filter fun i => weakRank sample score i ≤ cutoff).card ≤ cutoff := by
  let selected := sample.filter fun i => weakRank sample score i ≤ cutoff
  obtain empty | someMember := selected.eq_empty_or_nonempty
  · change selected.card ≤ cutoff
    simp [empty]
  · obtain ⟨worst, mem, minimal⟩ := selected.exists_min_image score someMember
    have subset : selected ⊆ sample.filter fun j => score worst ≤ score j := by
      intro i hi
      exact Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp hi).1, minimal i hi⟩
    exact (Finset.card_le_card subset).trans (Finset.mem_filter.mp mem).2

/-- Under uniformly assigned held-out indices, inclusive ties preserve the rank bound. -/
theorem weak_holdout_exceedance_bound {I S : Type*} [DecidableEq I] [LinearOrder S]
    (sample : Finset I) (score : I → S) (cutoff : ℕ) :
    ((sample.filter fun i => weakRank (sample.erase i) score i + 1 ≤ cutoff).card : ℝ) / sample.card ≤
      (cutoff : ℝ) / sample.card := by
  have equal : (sample.filter fun i => weakRank (sample.erase i) score i + 1 ≤ cutoff) =
      (sample.filter fun i => weakRank sample score i ≤ cutoff) := by
    apply Finset.filter_congr
    intro i hi
    rw [weak_rank_erase_add_one sample score i hi]
  rw [equal]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast weak_rank_extremes_at_most sample score cutoff

end WeakRank

/-- The fully certified share of a fixed paired panel lower bounds target accuracy.
    This holds for any per-item erosion bounds, including margins within a family. -/
theorem certified_panel_accuracy_lower {I : Type*} (sample : Finset I)
    (source target erosion : I → ℝ) (bounded : ∀ i ∈ sample, source i - target i ≤ erosion i) :
    ((sample.filter fun i => erosion i < source i).card : ℝ) / sample.card ≤
      ((sample.filter fun i => 0 < target i).card : ℝ) / sample.card := by
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast Finset.card_le_card (show (sample.filter fun i => erosion i < source i) ⊆
      (sample.filter fun i => 0 < target i) from by
    intro i hi
    obtain ⟨inPanel, positive⟩ := Finset.mem_filter.mp hi
    refine Finset.mem_filter.mpr ⟨inPanel, ?_⟩
    linarith [bounded i inPanel])

section DistributionShift

open scoped BigOperators

variable {I : Type*}

/-- Total variation on a finite common population, expressed as half of its L1 difference. -/
noncomputable def finiteVariation (population : Finset I) (source target : I → ℝ) : ℝ :=
  (∑ i ∈ population, |source i - target i|) / 2

/-- The sum of the positive probability differences equals total variation after normalization. -/
theorem positive_difference_mass (population : Finset I) (source target : I → ℝ)
    (normalized : (∑ i ∈ population, source i) = ∑ i ∈ population, target i) :
    (∑ i ∈ population, max (source i - target i) 0) = finiteVariation population source target := by
  have split : ∀ i, max (source i - target i) 0 =
      ((source i - target i) + |source i - target i|) / 2 := by
    intro i
    by_cases nonneg : 0 ≤ source i - target i
    · rw [max_eq_left nonneg, abs_of_nonneg nonneg]
      linarith
    · have nonpos : source i - target i ≤ 0 := (lt_of_not_ge nonneg).le
      rw [max_eq_right nonpos, abs_of_nonpos nonpos]
      linarith
  simp_rw [split, finiteVariation, div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib,
    Finset.sum_sub_distrib, normalized, sub_self, zero_add]

/-- On the same finite inputs, changing their probabilities changes any event by at most TV. -/
theorem event_mass_sub_le_variation (population : Finset I) (source target : I → ℝ)
    (normalized : (∑ i ∈ population, source i) = ∑ i ∈ population, target i)
    (event : I → Prop) [DecidablePred event] :
    (∑ i ∈ population.filter event, source i) - (∑ i ∈ population.filter event, target i) ≤
      finiteVariation population source target := by
  rw [← positive_difference_mass population source target normalized, ← Finset.sum_sub_distrib]
  rw [Finset.sum_filter]
  apply Finset.sum_le_sum
  intro i _
  by_cases member : event i
  · rw [if_pos member]
    exact le_max_left _ _
  · rw [if_neg member]
    exact le_max_right _ _

/-- The event of greater source probability achieves the transfer bound exactly. -/
theorem event_mass_variation_attained (population : Finset I) (source target : I → ℝ)
    (normalized : (∑ i ∈ population, source i) = ∑ i ∈ population, target i) :
    ((∑ i ∈ population.filter (fun i => target i < source i), source i) -
        (∑ i ∈ population.filter (fun i => target i < source i), target i)) =
      finiteVariation population source target := by
  rw [← positive_difference_mass population source target normalized, ← Finset.sum_sub_distrib, Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro i _
  by_cases high : target i < source i
  · rw [if_pos high, max_eq_left (sub_nonneg.mpr high.le)]
  · rw [if_neg high, max_eq_right (sub_nonpos.mpr (le_of_not_gt high))]

/-- With a coupled per-item erosion bound, target success is at least source
    certificate mass minus the known distribution shift. -/
theorem weighted_target_accuracy_lower (population : Finset I) (source target : I → ℝ)
    (normalized : (∑ i ∈ population, source i) = ∑ i ∈ population, target i)
    (nonneg : ∀ i ∈ population, 0 ≤ target i)
    (oldMargin newMargin erosion : I → ℝ)
    (bounded : ∀ i ∈ population, oldMargin i - newMargin i ≤ erosion i) :
    (∑ i ∈ population.filter (fun i => erosion i < oldMargin i), source i) -
      finiteVariation population source target ≤
    (∑ i ∈ population.filter (fun i => 0 < newMargin i), target i) := by
  have subset : population.filter (fun i => erosion i < oldMargin i) ⊆
      population.filter (fun i => 0 < newMargin i) := by
    intro i hi
    obtain ⟨inside, certified⟩ := Finset.mem_filter.mp hi
    refine Finset.mem_filter.mpr ⟨inside, ?_⟩
    linarith [bounded i inside]
  have expand := Finset.sum_le_sum_of_subset_of_nonneg subset (fun i hi _ =>
    nonneg i (Finset.mem_filter.mp hi).1)
  have shift := event_mass_sub_le_variation population source target normalized (fun i => erosion i < oldMargin i)
  linarith

end DistributionShift

end KAM.CalibrationRank
