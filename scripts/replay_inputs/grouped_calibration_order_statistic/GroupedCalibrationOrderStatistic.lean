import CalibrationRank
import Mathlib.Data.Multiset.Sort

/-!
Strict split-calibration order statistics with ties.

Each finite index is an exchangeability unit, such as a family. Sorting its
scores retains duplicate values. The probabilistic interpretation of the
deterministic count requires a uniformly assigned held-out unit.
-/

noncomputable section

namespace KAM.GroupedCalibrationOrderStatistic

section Sorted

variable {S : Type*} [LinearOrder S]

/-- Indexing a nondecreasing list tests a strict lower count, including
any multiplicities and without a distinct-score assumption. -/
theorem sorted_get_lt_iff_strict_count (ordered : List S) (sorted : ordered.Sorted (· ≤ ·))
    (idx : Fin ordered.length) (cutoff : S) :
    ordered.get idx < cutoff ↔ idx.val + 1 ≤ ordered.countP (fun a => decide (a < cutoff)) := by
  induction ordered with
  | nil => exact Fin.elim0 idx
  | cons head tail ih =>
    obtain ⟨headLower, tailSorted⟩ := List.pairwise_cons.mp sorted
    by_cases headStrict : head < cutoff
    · cases idx using Fin.cases with
      | zero => simp [headStrict]
      | succ j => simpa [List.countP_cons, headStrict] using ih tailSorted j
    · have none (a : S) (present : a ∈ head::tail) : ¬ a < cutoff := by
        rcases List.mem_cons.mp present with same | inTail
        · exact same.symm ▸ headStrict
        · exact not_lt_of_ge ((le_of_not_gt headStrict).trans (headLower a inTail))
      have noCount : (head::tail).countP (fun a => decide (a < cutoff)) = 0 :=
        List.countP_eq_zero.2 (fun a present => by simp [none a present])
      have notBelow := none _ (List.get_mem (head::tail) idx)
      rw [noCount]
      constructor
      · intro impossible
        exact (notBelow impossible).elim
      · intro impossible
        omega

end Sorted

section Holdout

variable {I S : Type*} [DecidableEq I] [LinearOrder S]

def sortedOtherScores (sample : Finset I) (score : I → S) (held : I) : List S :=
  ((sample.erase held).val.map score).sort (· ≤ ·)

def strictLowerRank (sample : Finset I) (score : I → S) (held : I) : ℕ :=
  (sample.filter fun i => score i < score held).card

def exceedsKthOther (sample : Finset I) (score : I → S) (held : I) (k : ℕ) : Prop :=
  0 < k ∧ ∃ threshold, (sortedOtherScores sample score held)[k-1]? = some threshold ∧ score held > threshold

def exceedingHoldouts (sample : Finset I) (score : I → S) (k : ℕ) : Finset I := by
  classical
  exact sample.filter fun i => exceedsKthOther sample score i k

theorem sorted_other_scores_length (sample : Finset I) (score : I → S) (held : I) :
    (sortedOtherScores sample score held).length = (sample.erase held).card := by
  simp only [sortedOtherScores, Multiset.length_sort, Multiset.card_map]
  rfl

/-- Erasing the held-out index leaves its strict-lower count unchanged. -/
theorem strict_lower_erasure (sample : Finset I) (score : I → S) (held : I) :
    strictLowerRank (sample.erase held) score held = strictLowerRank sample score held := by
  unfold strictLowerRank
  congr 1
  ext i
  simp only [Finset.mem_filter, Finset.mem_erase]
  constructor
  · exact fun h => ⟨h.1.2, h.2⟩
  · intro h
    have distinct : i ≠ held := by rintro rfl; exact (lt_irrefl _) h.2
    exact ⟨⟨distinct, h.1⟩, h.2⟩

/-- A sorted multiset keeps the exact comparator count of the other indices. -/
theorem sorted_others_count_strict (sample : Finset I) (score : I → S) (held : I) :
    (sortedOtherScores sample score held).countP (fun x => decide (x < score held)) =
      strictLowerRank (sample.erase held) score held := by
  rw [← Multiset.coe_countP (p := fun x : S => x < score held)]
  unfold sortedOtherScores
  rw [Multiset.sort_eq, Multiset.countP_map]
  rfl

/-- The one-indexed kth order statistic is exceeded exactly when at least k
other scores are strictly smaller. Ties contribute zero to the lower count. -/
theorem exceeds_kth_iff_lower_rank (sample : Finset I) (score : I → S) (held : I) (k : ℕ)
    (positive : 0 < k) (valid : k ≤ (sample.erase held).card) :
    exceedsKthOther sample score held k ↔ k ≤ strictLowerRank sample score held := by
  have validIdx : k-1 < (sortedOtherScores sample score held).length := by
    rw [sorted_other_scores_length]
    omega
  let idx : Fin (sortedOtherScores sample score held).length := ⟨k-1, validIdx⟩
  have sorted : (sortedOtherScores sample score held).Sorted (· ≤ ·) :=
    Multiset.sort_sorted _ _
  have structural := sorted_get_lt_iff_strict_count (sortedOtherScores sample score held) sorted idx (score held)
  have rankIndex : idx.val+1 = k := by dsimp [idx]; omega
  rw [rankIndex, sorted_others_count_strict, strict_lower_erasure] at structural
  have element :
      (sortedOtherScores sample score held)[k-1]? = some ((sortedOtherScores sample score held).get idx) :=
    List.getElem?_eq_some_iff.mpr ⟨validIdx, rfl⟩
  simpa [exceedsKthOther, positive, element] using structural

omit [DecidableEq I] in
theorem lower_plus_weak_rank (sample : Finset I) (score : I → S) (held : I) :
    strictLowerRank sample score held + KAM.CalibrationRank.weakRank sample score held = sample.card := by
  simpa only [strictLowerRank, KAM.CalibrationRank.weakRank, not_lt] using
    (Finset.filter_card_add_filter_neg_card_eq_card (s := sample) (fun i => score i < score held))

/-- Counting held-out indices gives a worst-case count of n+1-k, even with ties. -/
theorem exceeding_holdouts_card_bound (sample : Finset I) (score : I → S) (n k : ℕ)
    (size : sample.card = n+1) (positive : 0 < k) (valid : k ≤ n) :
    (exceedingHoldouts sample score k).card ≤ n+1-k := by
  classical
  have classification : exceedingHoldouts sample score k =
      sample.filter (fun i => KAM.CalibrationRank.weakRank sample score i ≤ n+1-k) := by
    unfold exceedingHoldouts
    apply Finset.filter_congr
    intro i belongs
    have eraseCount : (sample.erase i).card = n := by
      rw [Finset.card_erase_of_mem belongs, size]
      omega
    rw [exceeds_kth_iff_lower_rank sample score i k positive (eraseCount.symm ▸ valid)]
    have partition := lower_plus_weak_rank sample score i
    omega
  rw [classification]
  exact KAM.CalibrationRank.weak_rank_extremes_at_most sample score (n+1-k)

/-- With all scores tied, a positive order-statistic index yields no strict exceedances. -/
theorem all_tied_has_no_exceedance (sample : Finset I) (score : I → S) (n k : ℕ) (common : S)
    (size : sample.card = n+1) (positive : 0 < k) (valid : k ≤ n)
    (allEqual : ∀ i ∈ sample, score i = common) :
    exceedingHoldouts sample score k = ∅ := by
  classical
  apply Finset.eq_empty_iff_forall_notMem.mpr
  intro i member
  have inSample := (Finset.mem_filter.mp member).1
  have exceed := (Finset.mem_filter.mp member).2
  have eraseCount : (sample.erase i).card = n := by
    rw [Finset.card_erase_of_mem inSample, size]
    omega
  have lower := (exceeds_kth_iff_lower_rank sample score i k positive (eraseCount.symm ▸ valid)).1 exceed
  have noLower : (sample.filter fun j => score j < score i) = ∅ := by
    apply Finset.eq_empty_iff_forall_notMem.mpr
    intro j below
    obtain ⟨jMem, strict⟩ := Finset.mem_filter.mp below
    rw [allEqual j jMem, allEqual i inSample] at strict
    exact (lt_irrefl common) strict
  unfold strictLowerRank at lower
  rw [noLower, Finset.card_empty] at lower
  omega

end Holdout

/-- The count fraction equals the exceedance probability only for a uniform
held-out index, conditional on the fixed finite multiset of units. -/
theorem uniform_holdout_exceedance_fraction {I : Type*} [DecidableEq I]
    (sample : Finset I) (score : I → ℝ) (n k : ℕ)
    (size : sample.card = n+1) (positive : 0 < k) (valid : k ≤ n) :
    ((exceedingHoldouts sample score k).card : ℝ) / (n+1) ≤
      ((n+1-k : ℕ) : ℝ) / (n+1) := by
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast exceeding_holdouts_card_bound sample score n k size positive valid

/-- A nonempty family maximum exceeds a common threshold exactly when
one of its member views exceeds that threshold. -/
theorem family_max_exceeds_iff_some_view {J S : Type*} [LinearOrder S]
    (family : Finset J) (score : J → S) (present : family.Nonempty) (threshold : S) :
    threshold < (family.image score).max' (present.image score) ↔
      ∃ view ∈ family, threshold < score view := by
  constructor
  · intro above
    obtain ⟨view, member, equal⟩ := Finset.mem_image.mp (Finset.max'_mem _ (present.image score))
    exact ⟨view, member, by simpa only [equal] using above⟩
  · rintro ⟨view, member, above⟩
    exact above.trans_le (Finset.le_max' _ _ (Finset.mem_image_of_mem score member))

end KAM.GroupedCalibrationOrderStatistic
