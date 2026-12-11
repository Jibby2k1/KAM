import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace ComplementaryEvidence

/-- One report has two indistinguishable completions in a full binary cross. -/
theorem single_report_ambiguous (a : Bool) :
    (a, false) ≠ (a, true) ∧ (a, false).1 = (a, true).1 := by
  cases a <;> decide

/-- Two known report values identify exactly one candidate in the cross. -/
theorem reports_identify (x y : Bool) :
    ∃! p : Bool × Bool, p.1 = x ∧ p.2 = y := by
  refine ⟨(x,y), ⟨rfl,rfl⟩, ?_⟩
  intro p hp
  exact Prod.ext hp.1 hp.2

def score (a b : Bool → ℝ) (p : Bool × Bool) : ℝ := a p.1 + b p.2

/-- Orthogonal evidence can be necessary and still combine additively.
Two strictly positive marginal gaps guarantee a unique additive winner. -/
theorem independent_gaps_suffice (x y : Bool) (a b : Bool → ℝ)
    (hx : a (!x) < a x) (hy : b (!y) < b y)
    (p : Bool × Bool) (hne : p ≠ (x,y)) :
    score a b p < score a b (x,y) := by
  rcases p with ⟨u,v⟩
  cases x <;> cases y <;> cases u <;> cases v <;>
    simp [score] at hx hy hne ⊢ <;> linarith

/-- When a foil shares the first coordinate, first-report scores cancel
exactly in its contrast with the target. -/
theorem first_report_cancels (a b : Bool → ℝ) (x y foil : Bool) :
    score a b (x,y) - score a b (x,foil) = b y - b foil := by
  unfold score
  linarith

end ComplementaryEvidence

#print axioms ComplementaryEvidence.single_report_ambiguous
#print axioms ComplementaryEvidence.reports_identify
#print axioms ComplementaryEvidence.independent_gaps_suffice
#print axioms ComplementaryEvidence.first_report_cancels
