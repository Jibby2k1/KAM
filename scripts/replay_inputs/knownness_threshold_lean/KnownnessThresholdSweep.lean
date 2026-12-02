import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Max
import Mathlib.Order.Interval.Set.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.SplitIfs

/-!
A fixed scalar knownness decision. A unique declared top is accepted only when
its confidence strictly exceeds a nonnegative threshold. A tie abstains
regardless of the confidence value provided for that view.

This file addresses given scores and exact real thresholds. In particular,
the finite best overlap has access to the labelled pair constraints.
-/

noncomputable section

namespace KAM.KnownnessThresholdSweep

structure Pair where
  knownUnique : Bool
  knownOwnerCorrect : Bool
  knownConfidence : ℝ
  absentUnique : Bool
  absentConfidence : ℝ

def correctRank (p : Pair) : Prop :=
  p.knownUnique = true ∧ p.knownOwnerCorrect = true

instance (p : Pair) : Decidable (correctRank p) := by
  unfold correctRank
  infer_instance

def acceptsAbsent (p : Pair) (t : ℝ) : Prop :=
  p.absentUnique = true ∧ t < p.absentConfidence

def effectiveAbsent (p : Pair) : ℝ :=
  if p.absentUnique = true then p.absentConfidence else 0

def left (p : Pair) : ℝ := max 0 (effectiveAbsent p)

def joint (p : Pair) (t : ℝ) : Prop :=
  0 ≤ t ∧ correctRank p ∧ t < p.knownConfidence ∧ ¬ acceptsAbsent p t

def feasible (p : Pair) : Prop := correctRank p ∧ left p < p.knownConfidence

theorem left_nonnegative (p : Pair) : 0 ≤ left p := le_max_left _ _

theorem rejects_absent_iff (p : Pair) {t : ℝ} (ht : 0 ≤ t) :
    ¬ acceptsAbsent p t ↔ effectiveAbsent p ≤ t := by
  cases h : p.absentUnique <;> simp [acceptsAbsent, effectiveAbsent, h, ht, not_lt]

/-- The infimum is allowed, whereas equality to known confidence abstains. -/
theorem joint_iff_interval (p : Pair) (t : ℝ) :
    joint p t ↔ correctRank p ∧ t ∈ Set.Ico (left p) p.knownConfidence := by
  constructor
  · rintro ⟨ht, hr, hk, ha⟩
    exact ⟨hr, max_le ht ((rejects_absent_iff p ht).mp ha), hk⟩
  · rintro ⟨hr, hl, hk⟩
    have ht : 0 ≤ t := (left_nonnegative p).trans hl
    have ha : effectiveAbsent p ≤ t := (le_max_right 0 (effectiveAbsent p)).trans hl
    exact ⟨ht, hr, hk, (rejects_absent_iff p ht).mpr ha⟩

/-- An incorrect ranked owner or tied known top gives the empty joint region. -/
theorem exact_joint_region (p : Pair) :
    {t | joint p t} =
      if correctRank p then Set.Ico (left p) p.knownConfidence else (∅ : Set ℝ) := by
  classical
  ext t
  by_cases h : correctRank p <;> simp [joint_iff_interval, h]

theorem left_solves_iff_feasible (p : Pair) : joint p (left p) ↔ feasible p := by
  simp [joint_iff_interval, feasible, Set.mem_Ico]

theorem no_acceptance_at_known_equality (p : Pair) : ¬ joint p p.knownConfidence := by
  simp [joint_iff_interval, Set.mem_Ico]

theorem threshold_exists_iff_feasible (p : Pair) : (∃ t, joint p t) ↔ feasible p := by
  constructor
  · rintro ⟨t, good⟩
    obtain ⟨hr, hl, hk⟩ := (joint_iff_interval p t).mp good
    exact ⟨hr, hl.trans_lt hk⟩
  · intro good
    exact ⟨left p, (left_solves_iff_feasible p).mpr good⟩

theorem no_joint_of_wrong_rank (p : Pair) (bad : ¬ correctRank p) :
    ¬ ∃ t, joint p t := by
  rw [threshold_exists_iff_feasible]
  exact fun h => bad h.1

theorem no_joint_of_nonpositive_known (p : Pair) (hz : p.knownConfidence ≤ 0) :
    ¬ ∃ t, joint p t := by
  rw [threshold_exists_iff_feasible]
  exact fun h => (not_lt_of_ge (hz.trans (left_nonnegative p))) h.2

/-- Once the rank is right, an absent top at least as confident as the
known top forces an empty half-open interval. -/
theorem no_joint_of_wrong_confidence_order (p : Pair)
    (order : p.knownConfidence ≤ effectiveAbsent p) : ¬ ∃ t, joint p t := by
  rw [threshold_exists_iff_feasible]
  exact fun h => (not_lt_of_ge (order.trans (le_max_right 0 (effectiveAbsent p)))) h.2

/-- Exclusive failure categories are tested in rank, then nonpositive score,
then overlap order. A tied absent top contributes the effective lower value zero. -/
inductive FailureClass where
  | wrongRank
  | nonpositive
  | confidenceConflict
  | admits
  deriving DecidableEq

def classify (p : Pair) : FailureClass := by
  classical
  exact if correctRank p then
    if p.knownConfidence ≤ 0 then .nonpositive
    else if p.knownConfidence ≤ left p then .confidenceConflict else .admits
  else .wrongRank

theorem classify_wrong_rank (p : Pair) :
    classify p = .wrongRank ↔ ¬ correctRank p := by
  unfold classify
  split_ifs <;> simp_all

theorem classify_nonpositive (p : Pair) :
    classify p = .nonpositive ↔ correctRank p ∧ p.knownConfidence ≤ 0 := by
  unfold classify
  split_ifs <;> simp_all

theorem classify_conflict (p : Pair) :
    classify p = .confidenceConflict ↔
      correctRank p ∧ 0 < p.knownConfidence ∧ p.knownConfidence ≤ left p := by
  unfold classify
  split_ifs <;> simp_all

theorem classify_admits (p : Pair) :
    classify p = .admits ↔ feasible p := by
  unfold classify feasible
  split_ifs with hr h0 h1
  · have hLeft := not_lt_of_ge (h0.trans (left_nonnegative p))
    simp [hr, hLeft]
  · simp [hr, not_lt_of_ge h1]
  · simp [hr, lt_of_not_ge h1]
  · simp [hr]

def covered {I : Type*} (panel : Finset I) (row : I → Pair) (t : ℝ) : Finset I := by
  classical
  exact panel.filter fun i => joint (row i) t

def endpoints {I : Type*} (panel : Finset I) (row : I → Pair) : Finset ℝ := by
  classical
  exact insert 0 ((panel.filter fun i => feasible (row i)).image fun i => left (row i))

theorem mem_covered {I : Type*} (panel : Finset I) (row : I → Pair) (t : ℝ) (i : I) :
    i ∈ covered panel row t ↔ i ∈ panel ∧ joint (row i) t := by
  classical
  simp [covered]

theorem zero_mem_endpoints {I : Type*} (panel : Finset I) (row : I → Pair) :
    0 ∈ endpoints panel row := by
  classical
  simp [endpoints]

theorem left_mem_endpoints {I : Type*} (panel : Finset I) (row : I → Pair)
    (i : I) (hi : i ∈ panel) (hf : feasible (row i)) : left (row i) ∈ endpoints panel row := by
  classical
  apply Finset.mem_insert_of_mem
  exact Finset.mem_image.mpr ⟨i, Finset.mem_filter.mpr ⟨hi, hf⟩, rfl⟩

theorem endpoints_nonnegative {I : Type*} (panel : Finset I) (row : I → Pair)
    (t : ℝ) (ht : t ∈ endpoints panel row) : 0 ≤ t := by
  classical
  change t ∈ insert 0 ((panel.filter fun i => feasible (row i)).image fun i => left (row i)) at ht
  rcases Finset.mem_insert.mp ht with rfl | h
  · exact le_rfl
  · obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp h
    exact left_nonnegative (row i)

/-- Move to the greatest left endpoint among the pairs already covered.
All those pairs survive because the new threshold is no larger than the old one.
When the covered set is empty, use zero. -/
theorem endpoint_dominates_coverage {I : Type*} (panel : Finset I) (row : I → Pair)
    (t : ℝ) (ht : 0 ≤ t) :
    ∃ e ∈ endpoints panel row, e ≤ t ∧ covered panel row t ⊆ covered panel row e := by
  classical
  let active := covered panel row t
  by_cases h : active.Nonempty
  · let lower := active.image fun i => left (row i)
    have hLower : lower.Nonempty := h.image _
    let e := lower.max' hLower
    have inLower : e ∈ lower := Finset.max'_mem lower hLower
    obtain ⟨j, hj, he⟩ := Finset.mem_image.mp inLower
    obtain ⟨inPanel, hJoint⟩ := (mem_covered panel row t j).mp hj
    have hf : feasible (row j) := (threshold_exists_iff_feasible _).mp ⟨t, hJoint⟩
    have heMem : e ∈ endpoints panel row := he ▸ left_mem_endpoints panel row j inPanel hf
    have heLe : e ≤ t := he ▸ ((joint_iff_interval _ _).mp hJoint).2.1
    refine ⟨e, heMem, heLe, ?_⟩
    intro i hi
    obtain ⟨member, good⟩ := (mem_covered panel row t i).mp hi
    obtain ⟨hr, _, hk⟩ := (joint_iff_interval _ _).mp good
    have iLower : left (row i) ∈ lower := Finset.mem_image_of_mem _ hi
    have hiLe : left (row i) ≤ e := lower.le_max' _ iLower
    exact (mem_covered panel row e i).mpr ⟨member,
      (joint_iff_interval _ _).mpr ⟨hr, hiLe, heLe.trans_lt hk⟩⟩
  · refine ⟨0, zero_mem_endpoints panel row, ht, ?_⟩
    intro i hi
    exact (h ⟨i, hi⟩).elim

/-- The best shared nonnegative threshold is attained in the finite set of
zero and feasible left endpoints, including the case of an empty panel. -/
theorem endpoint_attains_maximum {I : Type*} (panel : Finset I) (row : I → Pair) :
    ∃ e ∈ endpoints panel row, 0 ≤ e ∧
      ∀ t : ℝ, 0 ≤ t → (covered panel row t).card ≤ (covered panel row e).card := by
  classical
  let candidates := endpoints panel row
  have h : candidates.Nonempty := ⟨0, zero_mem_endpoints panel row⟩
  obtain ⟨e, he, best⟩ := Finset.exists_max_image candidates (fun k => (covered panel row k).card) h
  refine ⟨e, he, endpoints_nonnegative panel row e he, ?_⟩
  intro t ht
  obtain ⟨r, hr, _, cover⟩ := endpoint_dominates_coverage panel row t ht
  exact (Finset.card_le_card cover).trans (best r hr)

theorem individually_feasible_upper_bound {I : Type*} (panel : Finset I)
    (row : I → Pair) (t : ℝ) [DecidablePred (fun i => feasible (row i))] :
    (covered panel row t).card ≤ (panel.filter fun i => feasible (row i)).card := by
  apply Finset.card_le_card
  intro i hi
  obtain ⟨member, jointNow⟩ := (mem_covered panel row t i).mp hi
  exact Finset.mem_filter.mpr ⟨member, (threshold_exists_iff_feasible _).mp ⟨t, jointNow⟩⟩

/-- Exact pair-specific vs shared fixture. The absent tie of the first pair
ignores a displayed confidence of seven. The two intervals meet at one. -/
def demo : Bool → Pair
  | false => ⟨true, true, 1, false, 7⟩
  | true => ⟨true, true, 2, true, 1⟩

def demoPanel : Finset Bool := {false, true}

theorem demo_first (t : ℝ) : joint (demo false) t ↔ 0 ≤ t ∧ t < 1 := by
  rw [joint_iff_interval]
  norm_num [demo, left, effectiveAbsent, correctRank, Set.mem_Ico]

theorem demo_second (t : ℝ) : joint (demo true) t ↔ 1 ≤ t ∧ t < 2 := by
  rw [joint_iff_interval]
  norm_num [demo, left, effectiveAbsent, correctRank, Set.mem_Ico]

theorem demo_two_individual (i : Bool) : ∃ t, joint (demo i) t := by
  cases i
  · exact ⟨0, (demo_first 0).mpr ⟨le_rfl, zero_lt_one⟩⟩
  · exact ⟨1, (demo_second 1).mpr ⟨le_rfl, by norm_num⟩⟩

theorem demo_shared_at_most_one (t : ℝ) : (covered demoPanel demo t).card ≤ 1 := by
  classical
  by_cases h : t < 1
  · have included : covered demoPanel demo t ⊆ {false} := by
      intro i hi
      have pair := (mem_covered demoPanel demo t i).mp hi
      cases i
      · simp
      · exact (not_le_of_gt h ((demo_second t).mp pair.2).1).elim
    simpa using Finset.card_le_card included
  · have included : covered demoPanel demo t ⊆ {true} := by
      intro i hi
      have pair := (mem_covered demoPanel demo t i).mp hi
      cases i
      · exact (h ((demo_first t).mp pair.2).2).elim
      · simp
    simpa using Finset.card_le_card included

theorem demo_shared_one_attained : (covered demoPanel demo 0).card = 1 := by
  have zeroIncluded : false ∈ covered demoPanel demo 0 :=
    (mem_covered _ _ _ _).mpr ⟨by simp [demoPanel], (demo_first 0).mpr ⟨le_rfl, zero_lt_one⟩⟩
  exact Nat.le_antisymm (demo_shared_at_most_one 0) (Finset.card_pos.mpr ⟨false, zeroIncluded⟩)

end KAM.KnownnessThresholdSweep
