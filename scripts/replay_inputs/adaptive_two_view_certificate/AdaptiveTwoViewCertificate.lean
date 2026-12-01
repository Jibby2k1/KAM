import AnswerOrder
import GroupedCalibrationOrderStatistic
import Mathlib.Tactic.Ring

/-!
Decision safety for a real aligned-margin route. The initial and fallback
margins are independent supplied scores. An exact fallback or an explicit
fallback agreement premise is required to certify the deferred cases.
-/

noncomputable section

namespace KAM.AdaptiveTwoViewCertificate

open KAM.AnswerOrder (mirrored_half_gap_sign positive_decision_guard_sharp)
open KAM.GroupedCalibrationOrderStatistic (sortedOtherScores exceedsKthOther exceedingHoldouts
  exceeding_holdouts_card_bound)

def SameDecision (reference estimate : ℝ) : Prop :=
  (0 < reference ↔ 0 < estimate) ∧ (reference < 0 ↔ estimate < 0)

theorem same_decision_preserves_tie {reference estimate : ℝ}
    (agree : SameDecision reference estimate) : reference = 0 ↔ estimate = 0 := by
  have zero (x : ℝ) : x = 0 ↔ ¬ 0 < x ∧ ¬ x < 0 := by
    constructor
    · rintro rfl
      simp
    · exact fun h => le_antisymm (le_of_not_gt h.1) (le_of_not_gt h.2)
  rw [zero reference, zero estimate, agree.1, agree.2]

theorem accepted_sign_agrees (reference initial threshold : ℝ)
    (bound : |reference - initial| ≤ threshold) (accepted : threshold < |initial|) :
    SameDecision reference initial :=
  mirrored_half_gap_sign reference initial threshold bound accepted

theorem equality_allows_reference_tie (initial threshold : ℝ) (equal : |initial| = threshold) :
    |(0 : ℝ) - initial| ≤ threshold ∧ ¬ threshold < |initial| := by
  simp [equal]

/-- For a nonzero initial margin, the open guard is necessary and sufficient
for decision agreement uniformly over the allowed scalar interval. -/
theorem strict_guard_sharp (initial threshold : ℝ) (nonzero : initial ≠ 0) :
    (∀ reference, |reference - initial| ≤ threshold → SameDecision reference initial) ↔
      threshold < |initial| := by
  constructor
  · intro all
    by_contra rejected
    have bound : |(0 : ℝ) - initial| ≤ threshold := by simpa using le_of_not_gt rejected
    exact nonzero ((same_decision_preserves_tie (all 0 bound)).mp rfl)
  · exact fun accepted reference bound => accepted_sign_agrees reference initial threshold bound accepted

def oriented (forward : Bool) (margin : ℝ) : ℝ := if forward then margin else -margin

theorem same_decision_preserves_oriented_success {reference estimate : ℝ}
    (agree : SameDecision reference estimate) (forward : Bool) :
    (0 < oriented forward reference ↔ 0 < oriented forward estimate) := by
  cases forward
  · simpa [oriented] using agree.2
  · simpa [oriented] using agree.1

private theorem oriented_twice (forward : Bool) (margin : ℝ) :
    oriented forward (oriented forward margin) = margin := by
  cases forward <;> simp [oriented]

private theorem oriented_error (forward : Bool) (s m : ℝ) :
    |oriented forward s - oriented forward m| = |s - m| := by
  cases forward
  · simp only [oriented, Bool.false_eq_true, if_false]
    rw [show -s - -m = -(s - m) by ring, abs_neg]
  · simp [oriented]

/-- Guaranteeing a particular positive oriented margin requires that
oriented initial margin itself to clear the error bound. -/
theorem oriented_guard_sharp (forward : Bool) (initial threshold : ℝ)
    (nonnegative : 0 ≤ threshold) :
    (∀ reference, |reference - initial| ≤ threshold → 0 < oriented forward reference) ↔
      threshold < oriented forward initial := by
  rw [← positive_decision_guard_sharp (oriented forward initial) threshold nonnegative]
  constructor
  · intro all reference bound
    have transformed := oriented_error forward reference (oriented forward initial)
    rw [oriented_twice] at transformed
    have originalBound : |oriented forward reference - initial| ≤ threshold := by
      rwa [transformed]
    simpa only [oriented_twice] using all (oriented forward reference) originalBound
  · intro all reference bound
    exact all (oriented forward reference) (by rwa [oriented_error])

def adaptive (initial fallback threshold : ℝ) : ℝ :=
  if threshold < |initial| then initial else fallback

/-- The chosen branch only needs its own guarantee. -/
theorem adaptive_safe (reference initial fallback threshold : ℝ)
    (acceptBound : threshold < |initial| → |reference - initial| ≤ threshold)
    (fallbackAgreement : ¬ threshold < |initial| → SameDecision reference fallback) :
    SameDecision reference (adaptive initial fallback threshold) := by
  by_cases accepted : threshold < |initial|
  · simpa only [adaptive, if_pos accepted] using
      accepted_sign_agrees reference initial threshold (acceptBound accepted) accepted
  · simpa only [adaptive, if_neg accepted] using fallbackAgreement accepted

theorem adaptive_exact_fallback (reference initial threshold : ℝ)
    (initialBound : |reference - initial| ≤ threshold) :
    SameDecision reference (adaptive initial reference threshold) :=
  adaptive_safe reference initial reference threshold (fun _ => initialBound)
    (fun _ => ⟨Iff.rfl, Iff.rfl⟩)

/-- A separate error budget can certify a staged fallback when its own
strict margin clears that budget. -/
theorem adaptive_with_bounded_fallback (reference initial staged threshold stageBudget : ℝ)
    (acceptBound : threshold < |initial| → |reference - initial| ≤ threshold)
    (stageBound : ¬ threshold < |initial| → |reference - staged| ≤ stageBudget)
    (stageSeparated : ¬ threshold < |initial| → stageBudget < |staged|) :
    SameDecision reference (adaptive initial staged threshold) :=
  adaptive_safe reference initial staged threshold acceptBound (fun rejected =>
    accepted_sign_agrees reference staged stageBudget (stageBound rejected) (stageSeparated rejected))

theorem fitting_initial_budget_does_not_certify_fallback :
    |(1 : ℝ) - 0| ≤ 1 ∧ ¬ SameDecision 1 (adaptive 0 (-1) 1) := by
  norm_num [SameDecision, adaptive]

theorem equal_size_staged_pool (a₀ a₁ b₀ b₁ : ℝ) :
    ((a₀ + a₁) / 2 + (b₀ + b₁) / 2) / 2 = (a₀ + a₁ + b₀ + b₁) / 4 := by
  ring

theorem staged_pool_error (referenceA referenceB actualA actualB errorA errorB : ℝ)
    (boundA : |referenceA - actualA| ≤ errorA) (boundB : |referenceB - actualB| ≤ errorB) :
    |(referenceA + referenceB) / 2 - (actualA + actualB) / 2| ≤ (errorA + errorB) / 2 := by
  rw [abs_le] at boundA boundB ⊢
  constructor <;> linarith [boundA.1, boundA.2, boundB.1, boundB.2]

def pairDiscrepancy (reference initial : Bool → ℝ) : ℝ :=
  max |reference false - initial false| |reference true - initial true|

theorem pair_bound_iff (reference initial : Bool → ℝ) (threshold : ℝ) :
    pairDiscrepancy reference initial ≤ threshold ↔
      ∀ source, |reference source - initial source| ≤ threshold := by
  rw [pairDiscrepancy, max_le_iff]
  refine ⟨?_, fun all => ⟨all false, all true⟩⟩
  rintro ⟨first, second⟩ source
  cases source
  · exact first
  · exact second

def PairAgrees (reference initial fallback : Bool → ℝ) (threshold : ℝ) : Prop :=
  ∀ source, SameDecision (reference source) (adaptive (initial source) (fallback source) threshold)

theorem pair_safe (reference initial fallback : Bool → ℝ) (threshold : ℝ)
    (initialBound : pairDiscrepancy reference initial ≤ threshold)
    (fallbackAgreement : ∀ source, ¬ threshold < |initial source| →
      SameDecision (reference source) (fallback source)) :
    PairAgrees reference initial fallback threshold := by
  intro source
  have sourceBound := (pair_bound_iff reference initial threshold).mp initialBound source
  exact adaptive_safe (reference source) (initial source) (fallback source) threshold
    (fun _ => sourceBound) (fallbackAgreement source)

theorem pair_agreement_preserves_strict_em (reference initial fallback : Bool → ℝ)
    (threshold : ℝ) (target : Bool → Bool) (agree : PairAgrees reference initial fallback threshold) :
    (∀ source, 0 < oriented (target source) (reference source)) ↔
    (∀ source, 0 < oriented (target source) (adaptive (initial source) (fallback source) threshold)) := by
  constructor
  · intro all source
    exact (same_decision_preserves_oriented_success (agree source) (target source)).mp (all source)
  · intro all source
    exact (same_decision_preserves_oriented_success (agree source) (target source)).mpr (all source)

theorem pair_failure_requires_exceedance (reference initial fallback : Bool → ℝ) (threshold : ℝ)
    (fallbackAgreement : ∀ source, ¬ threshold < |initial source| →
      SameDecision (reference source) (fallback source))
    (disagrees : ¬ PairAgrees reference initial fallback threshold) :
    threshold < pairDiscrepancy reference initial :=
  lt_of_not_ge (fun initialBound => disagrees (pair_safe _ _ _ _ initialBound fallbackAgreement))

section Calibration

variable {I : Type*} [DecidableEq I]

def failedPairs (sample : Finset I) (reference initial fallback : I → Bool → ℝ) (threshold : I → ℝ) :
    Finset I := by
  classical
  exact sample.filter fun i => ¬ PairAgrees (reference i) (initial i) (fallback i) (threshold i)

/-- Deterministic leave-one-pair-out count. A probability statement needs a
uniform or exchangeable holdout assignment at the whole-pair level. -/
theorem max_calibrated_pair_failure_count (sample : Finset I)
    (reference initial fallback : I → Bool → ℝ) (threshold : I → ℝ) (n : ℕ)
    (sampleSize : sample.card = n + 1) (positive : n > 0)
    (calibrated : ∀ i ∈ sample,
      (sortedOtherScores sample (fun j => pairDiscrepancy (reference j) (initial j)) i)[n-1]? =
        some (threshold i))
    (fallbackAgreement : ∀ i ∈ sample, ∀ source, ¬ threshold i < |initial i source| →
      SameDecision (reference i source) (fallback i source)) :
    (failedPairs sample reference initial fallback threshold).card ≤ 1 := by
  classical
  let score := fun j => pairDiscrepancy (reference j) (initial j)
  have subset : failedPairs sample reference initial fallback threshold ⊆
      exceedingHoldouts sample score n := by
    intro i hi
    obtain ⟨within, disagreement⟩ := Finset.mem_filter.mp hi
    have exceed := pair_failure_requires_exceedance (reference i) (initial i) (fallback i)
      (threshold i) (fallbackAgreement i within) disagreement
    have chosen : exceedsKthOther sample score i n := ⟨positive, threshold i, calibrated i within, exceed⟩
    exact Finset.mem_filter.mpr ⟨within, chosen⟩
  have rankBound := exceeding_holdouts_card_bound sample score n n sampleSize positive (le_refl n)
  exact (Finset.card_le_card subset).trans (rankBound.trans (by omega))

end Calibration

end KAM.AdaptiveTwoViewCertificate
