import Mathlib.Data.Finset.Card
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

end KAM.CalibrationRank
