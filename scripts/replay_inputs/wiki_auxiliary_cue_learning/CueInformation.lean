import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.List.TakeDrop
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace CueInformation

/-- Loss on the actual target word under teacher forcing. Histories are newest first. -/
def wordLoss {Byte : Type} (loss : List Byte → Byte → ℝ) (width : ℕ)
    (history : List Byte) : List Byte → ℝ
  | [] => 0
  | b :: rest => loss (history.take width) b + wordLoss loss width (b :: history) rest

/-- Any finite-window byte predictor has exactly the same loss across all target
positions when the target word and the recent prefix are fixed. -/
theorem old_edit_word_loss {Byte : Type} (loss : List Byte → Byte → ℝ)
    (width : ℕ) (recent old alternate word : List Byte) (enough : width ≤ recent.length) :
    wordLoss loss width (recent ++ old) word =
      wordLoss loss width (recent ++ alternate) word := by
  induction word generalizing recent with
  | nil => rfl
  | cons b rest ih =>
    simp only [wordLoss, List.take_append_of_le_length enough]
    exact congrArg (fun v => loss (List.take width recent) b + v)
      (ih (b :: recent) (by simpa using Nat.le_succ_of_le enough))

/-- Relative entropy for positive categorical distributions. -/
noncomputable def kl {I : Type} [Fintype I] (p q : I → ℝ) : ℝ :=
  ∑ i, p i * (Real.log (p i) - Real.log (q i))

/-- The expected log-loss cost of predicting another probability law is nonnegative. -/
theorem kl_nonnegative {I : Type} [Fintype I] (p q : I → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (pn : ∑ i, p i = 1) (qn : ∑ i, q i = 1) : 0 ≤ kl p q := by
  have bound (i : I) : q i - p i ≥ p i * (Real.log (q i) - Real.log (p i)) := by
    have h := Real.log_le_sub_one_of_pos (div_pos (hq i) (hp i))
    rw [Real.log_div (ne_of_gt (hq i)) (ne_of_gt (hp i))] at h
    calc
      q i - p i = p i * (q i / p i - 1) := by field_simp [ne_of_gt (hp i)]
      _ ≥ p i * (Real.log (q i) - Real.log (p i)) :=
        mul_le_mul_of_nonneg_left h (le_of_lt (hp i))
  unfold kl
  have v (i : I) : p i - q i ≤ p i * (Real.log (p i) - Real.log (q i)) := by
    have h := bound i
    nlinarith only [h]
  have h := Finset.sum_le_sum (s := Finset.univ) (fun i _ => v i)
  simpa [Finset.sum_sub_distrib,pn,qn] using h

/-- When each cue has a specified true target law, using that law gains
nonnegative expected log score relative to a common cue-blind prediction. -/
theorem cue_bayes_gain {Cue Target : Type} [Fintype Cue] [Fintype Target]
    (weights : Cue → ℝ) (p : Cue → Target → ℝ) (q : Target → ℝ)
    (hw : ∀ a, 0 ≤ weights a) (hp : ∀ a i, 0 < p a i) (hq : ∀ i, 0 < q i)
    (pn : ∀ a, ∑ i, p a i = 1) (qn : ∑ i, q i = 1) :
    0 ≤ ∑ a, weights a * kl (p a) q := by
  exact Finset.sum_nonneg (fun a _ => mul_nonneg (hw a) (kl_nonnegative (p a) q (hp a) hq (pn a) qn))

end CueInformation

#print axioms CueInformation.old_edit_word_loss
#print axioms CueInformation.kl_nonnegative
#print axioms CueInformation.cue_bayes_gain
