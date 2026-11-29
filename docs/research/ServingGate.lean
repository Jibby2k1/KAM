import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Analysis.Normed.Field.Basic
import Mathlib.Data.Finset.Filter
import Mathlib.Tactic.Linarith

/-!
### Certified two-wave decisions

The first wave creates one calibrated margin per request. The second wave
is a set of independent reads on low-margin requests. The theorems apply to
real-valued margins and explicitly assume independent per-request results.
-/

namespace KAM.ServingGate

def deferred (threshold margin : ℝ) : Prop := |margin| ≤ threshold

theorem absolute_margin_error {reference realized scoreOffset actualOffset scoreErr offsetErr : ℝ}
    (readError : |realized - reference| ≤ scoreErr)
    (calibrationError : |actualOffset - scoreOffset| ≤ offsetErr) :
    |(realized - actualOffset) - (reference - scoreOffset)| ≤ scoreErr + offsetErr := by
  have asDifference : (realized - actualOffset) - (reference - scoreOffset) =
      (realized - reference) - (actualOffset - scoreOffset) := by linarith
  rw [asDifference]
  exact (abs_sub _ _).trans (add_le_add readError calibrationError)

theorem absolute_defer_is_stable {reference realized threshold used error cutoffError : ℝ}
    (marginError : |realized - reference| ≤ error) (thresholdError : |used - threshold| ≤ cutoffError)
    (interior : |reference| + error + cutoffError ≤ threshold) : deferred used realized := by
  have margin := (abs_sub_abs_le_abs_sub realized reference).trans marginError
  unfold deferred
  linarith [(abs_le.mp thresholdError).1]

theorem absolute_accept_is_stable {reference realized threshold used error cutoffError : ℝ}
    (marginError : |realized - reference| ≤ error) (thresholdError : |used - threshold| ≤ cutoffError)
    (exterior : threshold + error + cutoffError < |reference|) : ¬ deferred used realized := by
  rw [abs_sub_comm] at marginError
  have margin := (abs_sub_abs_le_abs_sub reference realized).trans marginError
  unfold deferred
  linarith [(abs_le.mp thresholdError).2]

theorem separated_gate_is_stable {reference realized threshold used error cutoffError : ℝ}
    (marginError : |realized - reference| ≤ error) (thresholdError : |used - threshold| ≤ cutoffError)
    (separated : |reference| + error + cutoffError ≤ threshold ∨ threshold + error + cutoffError < |reference|) :
    deferred used realized ↔ deferred threshold reference := by
  have e : 0 ≤ error := (abs_nonneg _).trans marginError
  have c : 0 ≤ cutoffError := (abs_nonneg _).trans thresholdError
  rcases separated with inner | outer
  · have native : deferred threshold reference := by unfold deferred; linarith
    simp [native, absolute_defer_is_stable marginError thresholdError inner]
  · have native : ¬ deferred threshold reference := by unfold deferred; linarith
    simp [native, absolute_accept_is_stable marginError thresholdError outer]

theorem two_wave_signed_error {a b a' b' eA eB : ℝ}
    (first : |a' - a| ≤ eA) (second : |b' - b| ≤ eB) : |(b' - a') - (b - a)| ≤ eA + eB := by
  rw [show (b' - a') - (b - a) = (b' - b) - (a' - a) by linarith, add_comm eA eB]
  exact (abs_sub _ _).trans (add_le_add second first)

theorem two_wave_positive_sign_stable {a b a' b' eA eB : ℝ}
    (first : |a' - a| ≤ eA) (second : |b' - b| ≤ eB) (separation : eA + eB < b - a) : 0 < b' - a' := by
  linarith [(abs_le.mp (two_wave_signed_error first second)).1]

theorem two_wave_negative_sign_stable {a b a' b' eA eB : ℝ}
    (first : |a' - a| ≤ eA) (second : |b' - b| ≤ eB) (separation : b - a < -(eA + eB)) : b' - a' < 0 := by
  linarith [(abs_le.mp (two_wave_signed_error first second)).2]

/-- The selected subset plus scatter gives the same pointwise result as serial gating. -/
theorem scatter_matches_serial {I V : Type*} [DecidableEq I] (arrivals : Finset I) (send : I → Bool)
    (first second : I → V) {i : I} (arrived : i ∈ arrivals) :
    (if i ∈ arrivals.filter (fun j => send j = true) then second i else first i) =
      (if send i = true then second i else first i) := by
  simp [Finset.mem_filter, arrived]

end KAM.ServingGate
