import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Max

/-!
### Exact limits of a shared first-token abstention threshold

The gate emits a canonical abstention when its score lead reaches the threshold.
Otherwise it uses a fixed alternate decoded response. For each pair, the intact
alternate may match the gold answer and the incomplete alternate may itself
normalize to a valid abstention. These flags describe held-out readout behavior.
-/

namespace KAM.AbstentionThreshold

structure Pair where
  intactLead : ℝ
  incompleteLead : ℝ
  alternateAnswersIntact : Prop
  alternateRejectsIncomplete : Prop

def answersIntact (p : Pair) (threshold : ℝ) : Prop :=
  if threshold ≤ p.intactLead then False else p.alternateAnswersIntact

def rejectsIncomplete (p : Pair) (threshold : ℝ) : Prop :=
  if threshold ≤ p.incompleteLead then True else p.alternateRejectsIncomplete

def joint (p : Pair) (threshold : ℝ) : Prop :=
  answersIntact p threshold ∧ rejectsIncomplete p threshold

theorem answers_intact_iff (p : Pair) (threshold : ℝ) :
    answersIntact p threshold ↔ p.alternateAnswersIntact ∧ p.intactLead < threshold := by
  by_cases h : threshold ≤ p.intactLead
  · simp [answersIntact, h, not_lt.mpr h]
  · simp [answersIntact, h, lt_of_not_ge h]

theorem rejects_incomplete_iff (p : Pair) (threshold : ℝ) :
    rejectsIncomplete p threshold ↔ p.alternateRejectsIncomplete ∨ threshold ≤ p.incompleteLead := by
  by_cases h : threshold ≤ p.incompleteLead <;> simp [rejectsIncomplete, h]

/-- The successful region is a half-open interval, or a ray when the alternate can reject. -/
theorem joint_iff (p : Pair) (threshold : ℝ) :
    joint p threshold ↔ p.alternateAnswersIntact ∧ p.intactLead < threshold ∧
      (p.alternateRejectsIncomplete ∨ threshold ≤ p.incompleteLead) := by
  rw [joint, answers_intact_iff, rejects_incomplete_iff, and_assoc]

theorem threshold_can_solve_pair_iff (p : Pair) :
    (∃ threshold, joint p threshold) ↔ p.alternateAnswersIntact ∧
      (p.alternateRejectsIncomplete ∨ p.intactLead < p.incompleteLead) := by
  constructor
  · rintro ⟨threshold, h⟩
    obtain ⟨answers, lower, rejects | upper⟩ := (joint_iff p threshold).mp h
    · exact ⟨answers, Or.inl rejects⟩
    · exact ⟨answers, Or.inr (lower.trans_le upper)⟩
  · rintro ⟨answers, rejects | separated⟩
    · exact ⟨p.intactLead + 1, (joint_iff p _).mpr
        ⟨answers, lt_add_of_pos_right _ zero_lt_one, Or.inl rejects⟩⟩
    · exact ⟨p.incompleteLead, (joint_iff p _).mpr ⟨answers, separated, Or.inr le_rfl⟩⟩

theorem raising_threshold_preserves_intact_success (p : Pair) {a b : ℝ} (order : a ≤ b)
    (success : answersIntact p a) : answersIntact p b := by
  obtain ⟨answers, lower⟩ := (answers_intact_iff p a).mp success
  exact (answers_intact_iff p b).mpr ⟨answers, lower.trans_le order⟩

theorem lowering_threshold_preserves_incomplete_success (p : Pair) {a b : ℝ} (order : a ≤ b)
    (success : rejectsIncomplete p b) : rejectsIncomplete p a := by
  apply (rejects_incomplete_iff p a).mpr
  rcases (rejects_incomplete_iff p b).mp success with rejects | upper
  · exact Or.inl rejects
  · exact Or.inr (order.trans upper)

/-- Per-pair threshold feasibility upper-bounds the successes of any single shared cutoff. -/
theorem panel_individual_ceiling {Case : Type*} (panel : Finset Case) (pair : Case → Pair)
    (threshold : ℝ) [DecidablePred (fun i => joint (pair i) threshold)]
    [DecidablePred (fun i => (pair i).alternateAnswersIntact ∧
      ((pair i).alternateRejectsIncomplete ∨ (pair i).intactLead < (pair i).incompleteLead))] :
    (panel.filter (fun i => joint (pair i) threshold)).card ≤
      (panel.filter (fun i => (pair i).alternateAnswersIntact ∧
        ((pair i).alternateRejectsIncomplete ∨ (pair i).intactLead < (pair i).incompleteLead))).card := by
  apply Finset.card_le_card
  intro i hi
  obtain ⟨member, success⟩ := Finset.mem_filter.mp hi
  exact Finset.mem_filter.mpr ⟨member, (threshold_can_solve_pair_iff (pair i)).mp ⟨threshold, success⟩⟩

/-- It is enough to search the observed leads and a sentinel above every lead. -/
theorem finite_breakpoint_replay (leads : Finset ℝ) (threshold sentinel : ℝ)
    (above : ∀ x ∈ leads, x < sentinel) :
    ∃ candidate ∈ insert sentinel leads, ∀ x ∈ leads, (threshold ≤ x ↔ candidate ≤ x) := by
  classical
  let feasible := leads.filter (threshold ≤ ·)
  by_cases h : feasible.Nonempty
  · let first := feasible.min' h
    have first_mem : first ∈ feasible := Finset.min'_mem _ _
    obtain ⟨original, lower⟩ := Finset.mem_filter.mp first_mem
    refine ⟨first, Finset.mem_insert_of_mem original, ?_⟩
    intro x mem
    exact ⟨fun high => feasible.min'_le x (Finset.mem_filter.mpr ⟨mem, high⟩), lower.trans⟩
  · refine ⟨sentinel, Finset.mem_insert_self _ _, ?_⟩
    intro x mem
    have noLower : ¬ threshold ≤ x := fun hx => h ⟨x, Finset.mem_filter.mpr ⟨mem, hx⟩⟩
    simp [noLower, not_le.mpr (above x mem)]

/-- All task outcomes on the panel replay at a member of the finite breakpoint set. -/
theorem panel_breakpoint_replay {Case : Type*} (panel : Finset Case) (pair : Case → Pair)
    (leads : Finset ℝ) (threshold sentinel : ℝ) (above : ∀ x ∈ leads, x < sentinel)
    (intact : ∀ i ∈ panel, (pair i).intactLead ∈ leads)
    (incomplete : ∀ i ∈ panel, (pair i).incompleteLead ∈ leads) :
    ∃ candidate ∈ insert sentinel leads, ∀ i ∈ panel,
      (answersIntact (pair i) threshold ↔ answersIntact (pair i) candidate) ∧
      (rejectsIncomplete (pair i) threshold ↔ rejectsIncomplete (pair i) candidate) ∧
      (joint (pair i) threshold ↔ joint (pair i) candidate) := by
  obtain ⟨candidate, mem, replay⟩ := finite_breakpoint_replay leads threshold sentinel above
  refine ⟨candidate, mem, ?_⟩
  intro i hi
  have kept := replay _ (intact i hi)
  have removed := replay _ (incomplete i hi)
  have answerEq : answersIntact (pair i) threshold ↔ answersIntact (pair i) candidate := by
    simp only [answers_intact_iff, ← not_le, kept]
  have rejectEq : rejectsIncomplete (pair i) threshold ↔ rejectsIncomplete (pair i) candidate := by
    simp only [rejects_incomplete_iff, removed]
  exact ⟨answerEq, rejectEq, and_congr answerEq rejectEq⟩

end KAM.AbstentionThreshold
