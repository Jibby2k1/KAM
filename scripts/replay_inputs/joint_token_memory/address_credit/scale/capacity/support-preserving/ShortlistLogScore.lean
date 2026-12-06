import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

namespace ShortlistLogScore

open scoped BigOperators

variable {Token : Type*} [DecidableEq Token]

noncomputable section

def eventProb (s : Finset Token) (mass : ℝ) (x : Token) : ℝ :=
  if x ∈ s then mass else 1 - mass

def fullProb (s : Finset Token) (mass : ℝ) (conditional : Token → ℝ) (x : Token) : ℝ :=
  eventProb s mass x * conditional x

/-- The sentence-level objective separates into a membership event and a
conditional token prediction at every position. -/
theorem token_loss (s : Finset Token) (mass : ℝ) (conditional : Token → ℝ)
    (x : Token) (h0 : 0 < mass) (h1 : mass < 1) (hq : 0 < conditional x) :
    -Real.log (fullProb s mass conditional x) =
      -Real.log (eventProb s mass x) - Real.log (conditional x) := by
  have h : 0 < eventProb s mass x := by
    by_cases hx : x ∈ s
    · simpa [eventProb,hx] using h0
    · simpa [eventProb,hx] using sub_pos.mpr h1
  rw [fullProb, Real.log_mul h.ne' hq.ne']
  ring

/-- Taking an expectation preserves the separation. This includes targets
outside the shortlist, whose conditional law is the complement law. -/
theorem weighted_loss [Fintype Token] (s : Finset Token) (mass : ℝ)
    (conditional truthWeight : Token → ℝ)
    (h0 : 0 < mass) (h1 : mass < 1) (hq : ∀ x, 0 < conditional x) :
    (∑ x, truthWeight x * (-Real.log (fullProb s mass conditional x))) =
      (∑ x, truthWeight x * (-Real.log (eventProb s mass x))) +
      (∑ x, truthWeight x * (-Real.log (conditional x))) := by
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro x _
  rw [token_loss s mass conditional x h0 h1 (hq x)]
  ring

end

#print axioms token_loss
#print axioms weighted_loss

end ShortlistLogScore
