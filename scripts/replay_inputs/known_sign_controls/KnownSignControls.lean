import AnchorMarginStability
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Deterministic local orientation from fixed known-sign controls.

Each index is one predeclared control. The proof assumes a strict majority
of valid pointwise sign guarantees. It makes no independence assumption
about the observed errors.
-/

noncomputable section

namespace KAM.KnownSignControls

open KAM.KeyNormBinding (cue correct)
open KAM.AnchorMarginStability (strict_scalar_sign_of_error)

def signedObservation (orientation : Bool) (signal : ℝ) : ℝ :=
  cue orientation * signal

/-- Unlabelled repetitions have a simultaneous orientation/sign gauge. -/
theorem sign_flip_leaves_raw_repeats_equal {I : Type*} (orientation : Bool) (latent : I → ℝ) :
    (fun j => signedObservation (!orientation) (-latent j)) =
      fun j => signedObservation orientation (latent j) := by
  funext j
  cases orientation <;> simp [signedObservation, cue]

/-- A deterministic raw estimator cannot be correct in both gauge-related worlds. -/
theorem raw_estimator_cannot_recover_both {I : Type*} (decode : (I → ℝ) → Bool)
    (orientation : Bool) (latent : I → ℝ) :
    ¬ (decode (fun j => signedObservation orientation (latent j)) = orientation ∧
       decode (fun j => signedObservation (!orientation) (-latent j)) = !orientation) := by
  rw [sign_flip_leaves_raw_repeats_equal orientation latent]
  rintro ⟨first, second⟩
  have contradictory := first.symm.trans second
  revert contradictory
  cases orientation <;> decide

/-- Even a fixed known positive control is ambiguous if a coherent repeated
error is unconstrained. Both worlds produce the constant observation one. -/
theorem coherent_bias_ambiguity {I : Type*} :
    (fun _ : I => signedObservation true 1 + 0) =
      fun _ => signedObservation false 1 + 2 := by
  funext j
  norm_num [signedObservation, cue]

def strictPositiveVote (measurement : ℝ) : Bool := decide (0 < measurement)

/-- An error strictly below an individual control margin gives the expected
raw sign after applying the unknown orientation. -/
theorem certified_control_vote (orientation : Bool) (signal observed : ℝ) (nonzero : signal ≠ 0)
    (within : |observed - signedObservation orientation signal| < |signal|) :
    strictPositiveVote observed = correct orientation (strictPositiveVote signal) := by
  cases orientation with
  | false =>
    have d : |observed - (-signal)| < |-signal| := by simpa [signedObservation, cue] using within
    have comparison := (strict_scalar_sign_of_error (-signal) observed d).1
    rw [neg_pos] at comparison
    rcases lt_or_gt_of_ne nonzero with negative | positive
    · have seen := comparison.2 negative
      simp [strictPositiveVote, correct, seen, not_lt_of_ge negative.le]
    · have seen : observed ≤ 0 := le_of_not_gt (fun h => (not_lt_of_ge positive.le) (comparison.1 h))
      simp [strictPositiveVote, correct, seen, positive]
  | true =>
    have d : |observed - signal| < |signal| := by simpa [signedObservation, cue] using within
    have comparison := (strict_scalar_sign_of_error signal observed d).1
    by_cases positive : 0 < signal
    · have seen := comparison.2 positive
      simp [strictPositiveVote, correct, seen, positive]
    · have seen : observed ≤ 0 := le_of_not_gt (fun h => positive (comparison.1 h))
      simp [strictPositiveVote, correct, seen, positive]

section Votes

variable {I : Type*}

def agreementCount (controls : Finset I) (known observed : I → Bool) (orientation : Bool) : ℕ :=
  (controls.filter fun j => observed j = correct orientation (known j)).card

def decodeOrientation (controls : Finset I) (known observed : I → Bool) : Bool :=
  decide (controls.card < 2 * agreementCount controls known observed true)

/-- Each observed bit agrees with exactly one of the two orientation hypotheses. -/
theorem agreement_count_partition (controls : Finset I) (known observed : I → Bool) :
    agreementCount controls known observed true + agreementCount controls known observed false =
      controls.card := by
  have complementary (j : I) :
      observed j = correct false (known j) ↔ ¬ observed j = correct true (known j) := by
    generalize known j = control
    generalize observed j = vote
    cases control <;> cases vote <;> decide
  have filterEq : (controls.filter fun j => observed j = correct false (known j)) =
      controls.filter (fun j => ¬ observed j = correct true (known j)) := by
    apply Finset.filter_congr
    intro j _
    exact complementary j
  unfold agreementCount
  rw [filterEq]
  exact Finset.filter_card_add_filter_neg_card_eq_card _

/-- Strict majority recovers the orientation, regardless of error dependence. -/
theorem strict_majority_decodes (controls : Finset I) (known observed : I → Bool) (orientation : Bool)
    (majority : controls.card < 2 * agreementCount controls known observed orientation) :
    decodeOrientation controls known observed = orientation := by
  cases orientation with
  | false =>
    have partition := agreement_count_partition controls known observed
    have notOther : ¬ controls.card < 2 * agreementCount controls known observed true := by omega
    simp [decodeOrientation, notOther]
  | true =>
    simp [decodeOrientation, majority]

theorem strict_majority_identifies_unique (controls : Finset I) (known observed : I → Bool)
    (s t : Bool)
    (sMajority : controls.card < 2 * agreementCount controls known observed s)
    (tMajority : controls.card < 2 * agreementCount controls known observed t) :
    s = t :=
  (strict_majority_decodes controls known observed s sMajority).symm.trans
    (strict_majority_decodes controls known observed t tMajority)

/-- A fixed certified majority suffices even if every uncertified error
is adversarially dependent on the rest. -/
theorem known_sign_controls_recover (controls certified : Finset I) (known : I → Bool)
    (signal observed : I → ℝ) (orientation : Bool)
    (inside : certified ⊆ controls) (majority : controls.card < 2 * certified.card)
    (nonzero : ∀ j ∈ certified, signal j ≠ 0)
    (knownSign : ∀ j ∈ certified, strictPositiveVote (signal j) = known j)
    (within : ∀ j ∈ certified,
      |observed j - signedObservation orientation (signal j)| < |signal j|) :
    decodeOrientation controls known (fun j => strictPositiveVote (observed j)) = orientation := by
  apply strict_majority_decodes
  have agreeSubset : certified ⊆
      controls.filter (fun j => strictPositiveVote (observed j) = correct orientation (known j)) := by
    intro j certifiedMember
    refine Finset.mem_filter.mpr ⟨inside certifiedMember, ?_⟩
    rw [← knownSign j certifiedMember]
    exact certified_control_vote orientation (signal j) (observed j)
      (nonzero j certifiedMember) (within j certifiedMember)
  have h := Finset.card_le_card agreeSubset
  change certified.card ≤ agreementCount controls known (fun j => strictPositiveVote (observed j)) orientation at h
  omega

end Votes

/-- At exactly half, the same two fixed positive controls and opposite
observations agree once with each orientation hypothesis. -/
theorem exact_half_is_ambiguous :
    agreementCount (Finset.univ : Finset Bool) (fun _ => true) id true = 1 ∧
    agreementCount (Finset.univ : Finset Bool) (fun _ => true) id false = 1 := by
  decide

/-- With the recovered orientation applied to an exact observed coordinate,
the local coordinate is returned in the reference convention. -/
theorem recovered_orientation_aligns_exact_coordinate (orientation decoded : Bool) (value : ℝ)
    (correctDecode : decoded = orientation) :
    cue decoded * signedObservation orientation value = value := by
  rw [correctDecode]
  cases orientation <;> simp [signedObservation, cue]

/-- After a correct orientation decode, an observed coordinate with error
below its own margin has the same sign as its reference value. -/
theorem recovered_orientation_preserves_noisy_coordinate_sign
    (orientation decoded : Bool) (value observed : ℝ) (correctDecode : decoded = orientation)
    (within : |observed - signedObservation orientation value| < |value|) :
    strictPositiveVote (cue decoded * observed) = strictPositiveVote value := by
  have errorSame : |cue decoded * observed - value| = |observed - signedObservation orientation value| := by
    rw [correctDecode]
    cases orientation with
    | false =>
      simp only [cue, signedObservation, neg_mul, one_mul]
      rw [show -observed - value = -(observed - -value) by ring, abs_neg]
    | true => simp [cue, signedObservation]
  have positive := (strict_scalar_sign_of_error value (cue decoded * observed)
    (errorSame.trans_lt within)).1
  unfold strictPositiveVote
  by_cases pos : 0 < value
  · have seen := positive.2 pos
    simp [pos, seen]
  · have seen : cue decoded * observed ≤ 0 := le_of_not_gt (fun z => pos (positive.1 z))
    simp [pos, seen]

end KAM.KnownSignControls
