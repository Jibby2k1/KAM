import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
### Head-level route supervision and downstream decisions

The counterexample is an exact two-head reader. Heads share the key-to-value bank
and have fixed, different coefficients in the output projection.
-/

namespace KAM.HeadRoles

open scoped BigOperators

def hits (routes : Bool × Bool) : ℕ :=
  (if routes.1 then 1 else 0) + (if routes.2 then 1 else 0)

noncomputable def projected (value : Bool → ℝ) (w₁ w₂ : ℝ) (route : Bool × Bool) : ℝ :=
  w₁ * value route.1 + w₂ * value route.2

/-- Increasing all-head evidence coverage can reverse a correct downstream score. -/
theorem more_hits_can_hurt : ∃ value : Bool → ℝ, ∃ w₁ w₂ : ℝ, ∃ before after : Bool × Bool,
    hits before = 1 ∧ hits after = 2 ∧ 0 < projected value w₁ w₂ before ∧
    projected value w₁ w₂ after < 0 := by
  refine ⟨(fun b => if b then 1 else 0), 1, -2, (true,false), (true,true), ?_⟩
  norm_num [hits, projected]

noncomputable def headLoss (p : ℝ) : ℝ := -Real.log p

theorem head_loss_nonnegative {p : ℝ} (hp : 0 < p) (hq : p ≤ 1) :
    0 ≤ headLoss p := by
  unfold headLoss
  exact neg_nonneg.mpr (Real.log_nonpos hp.le hq)

/-- A perfect first head makes a best-head objective zero for every legal second head. -/
theorem perfect_head_suffices_for_minimum {p : ℝ} (hp : 0 < p) (hq : p ≤ 1) :
    min (headLoss 1) (headLoss p) = 0 := by
  have perfect : headLoss 1 = 0 := by simp [headLoss]
  rw [perfect, min_eq_left (head_loss_nonnegative hp hq)]

/-- All-head averaging still penalizes the second head when the first one is perfect. -/
theorem all_head_loss_with_one_perfect {p : ℝ} (hp : 0 < p) (hq : p < 1) :
    0 < (headLoss 1 + headLoss p) / 2 := by
  have minus : Real.log p < 0 := Real.log_neg hp hq
  simp [headLoss]
  linarith

/-- The total loss on any legal collection of query heads is nonnegative. -/
theorem subset_head_loss_nonnegative {H : Type*} (heads : Finset H) (p : H → ℝ)
    (legal : ∀ h ∈ heads, 0 < p h ∧ p h ≤ 1) :
    0 ≤ ∑ h ∈ heads, headLoss (p h) := by
  exact Finset.sum_nonneg fun h hh => head_loss_nonnegative (legal h hh).1 (legal h hh).2

/-- For k perfect heads, the minimum over all subsets of that size is zero. -/
theorem perfect_subset_attains_minimum {H : Type*} (perfect candidate : Finset H) (p : H → ℝ)
    (allPerfect : ∀ h ∈ perfect, p h = 1)
    (legal : ∀ h ∈ candidate, 0 < p h ∧ p h ≤ 1) :
    (∑ h ∈ perfect, headLoss (p h)) = 0 ∧
      (∑ h ∈ perfect, headLoss (p h)) ≤ ∑ h ∈ candidate, headLoss (p h) := by
  have zero : (∑ h ∈ perfect, headLoss (p h)) = 0 := by
    exact Finset.sum_eq_zero fun h hh => by simp [headLoss, allPerfect h hh]
  exact ⟨zero, zero.symm ▸ subset_head_loss_nonnegative candidate p legal⟩

/-- With fixed per-head values and an additive readout, adding a set of routes
    changes the margin by precisely the sum of their signed contributions. -/
theorem added_routes_change_margin {H : Type*} [DecidableEq H] (before extra : Finset H)
    (contribution : H → ℝ) (disjoint : Disjoint before extra) :
    (∑ h ∈ before ∪ extra, contribution h) - (∑ h ∈ before, contribution h) =
      ∑ h ∈ extra, contribution h := by
  rw [Finset.sum_union disjoint]
  ring

/-- With fixed head contributions, coverage is monotone for all sets precisely
    when every extra head has a nonnegative projected contribution. -/
theorem coverage_monotone_iff_nonnegative {H : Type*} [DecidableEq H] (contribution : H → ℝ) :
    (∀ before after : Finset H, before ⊆ after →
      (∑ h ∈ before, contribution h) ≤ ∑ h ∈ after, contribution h) ↔
    ∀ h, 0 ≤ contribution h := by
  constructor
  · intro monotone h
    simpa using monotone ∅ {h} (Finset.empty_subset _)
  · intro nonnegative before after subset
    exact Finset.sum_le_sum_of_subset_of_nonneg subset fun h _ _ => nonnegative h

end KAM.HeadRoles
