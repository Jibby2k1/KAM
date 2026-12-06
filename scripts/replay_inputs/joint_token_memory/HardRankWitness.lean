import Mathlib.Data.Finset.Card
import Mathlib.Data.Real.Basic

namespace HardRankWitness

variable {ι : Type*}

/-- Strict rank counts weights above the candidate. It agrees with ordinary
rank when the weights are distinct. -/
noncomputable def rankAbove (s : Finset ι) (score : ι → ℝ) (i : ι) : ℕ :=
  by classical exact (s.filter fun j => score i < score j).card

/-- Comparing thresholds for the same scores reverses the number above. -/
theorem rank_anti (s : Finset ι) (score : ι → ℝ) {i j : ι}
    (h : score i ≤ score j) : rankAbove s score j ≤ rankAbove s score i := by
  classical
  unfold rankAbove
  exact Finset.card_le_card (fun x hx =>
    Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp hx).1,
      lt_of_le_of_lt h (Finset.mem_filter.mp hx).2⟩)

/-- A best correct candidate witnesses a top-k hit if any correct candidate
does. Scores may tie within either class. Assume strict score separation at
the selection boundary when interpreting this as membership in a fixed top-k. -/
theorem support_iff_best_rank (s correct : Finset ι) (score : ι → ℝ)
    (best : ι) (hb : best ∈ correct) (hm : ∀ i ∈ correct, score i ≤ score best)
    (k : ℕ) :
    (∃ i ∈ correct, rankAbove s score i < k) ↔ rankAbove s score best < k := by
  constructor
  · rintro ⟨i, hi, hk⟩
    exact lt_of_le_of_lt (rank_anti s score (hm i hi)) hk
  · intro h
    exact ⟨best, hb, h⟩

/-- All candidates ranked above the best correct candidate are wrong.
Thus top-k support can be trained and tested directly at the wrong-score
boundary, before mixing the resulting values into language logits. -/
theorem best_rank_counts_only_wrong [DecidableEq ι] (s correct : Finset ι) (score : ι → ℝ)
    (best : ι) (hm : ∀ i ∈ correct, score i ≤ score best) :
    rankAbove s score best = rankAbove (s \ correct) score best := by
  classical
  unfold rankAbove
  congr 1
  ext i
  simp only [Finset.mem_filter, Finset.mem_sdiff]
  constructor
  · rintro ⟨hs, hi⟩
    exact ⟨⟨hs, fun hc => (not_lt_of_ge (hm i hc)) hi⟩, hi⟩
  · rintro ⟨⟨hs, _⟩, hi⟩
    exact ⟨hs, hi⟩

#print axioms rank_anti
#print axioms support_iff_best_rank
#print axioms best_rank_counts_only_wrong

end HardRankWitness
