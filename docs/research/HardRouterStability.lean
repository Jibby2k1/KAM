import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Linarith

/-!
### Local stability of exact hard routing

The proxy scores and the reader's key-to-output function are separate inputs.
The zero-derivative guarantee concerns a router-only perturbation.
-/

namespace KAM.HardRouterStability

open Filter
open scoped Topology

def topSet {I : Type*} [DecidableEq I] (eligible selected : Finset I) (score : I → ℝ) : Prop :=
  selected ⊆ eligible ∧ ∀ i ∈ selected, ∀ j ∈ eligible, j ∉ selected → score j ≤ score i

/-- The strict score gap identifies one exact top set even after bounded score noise. -/
theorem exact_topset_stable {I : Type*} [DecidableEq I] (eligible keep candidate : Finset I)
    (before after : I → ℝ) (error : ℝ) (inside : keep ⊆ eligible)
    (size : keep.card = candidate.card) (chosen : topSet eligible candidate after)
    (gap : ∀ i ∈ keep, ∀ j ∈ eligible, j ∉ keep → 2 * error < before i - before j)
    (uniform : ∀ i ∈ eligible, |after i - before i| ≤ error) : candidate = keep := by
  have contains : keep ⊆ candidate := by
    intro i hi
    by_contra missing
    have opposite : ¬ candidate ⊆ keep := by
      intro subset
      have equal := Finset.eq_of_subset_of_card_le subset size.le
      exact missing (equal.symm ▸ hi)
    obtain ⟨j, hj, hj'⟩ := Finset.not_subset.mp opposite
    have a := (abs_le.mp (uniform i (inside hi))).1
    have b := (abs_le.mp (uniform j (chosen.1 hj))).2
    have g := gap i hi j (chosen.1 hj) hj'
    have order := chosen.2 j hj i (inside hi) missing
    linarith
  exact (Finset.eq_of_subset_of_card_le contains size.symm.le).symm

/-- If only the router varies inside a strict score gap, a read depending on
    its selected set is locally constant. -/
theorem router_only_read_locally_constant {I : Type*} [DecidableEq I] {V : Type*}
    (eligible keep : Finset I) (score : ℝ → I → ℝ) (choose : ℝ → Finset I)
    (read : Finset I → V) (center error : ℝ) (inside : keep ⊆ eligible)
    (gap : ∀ i ∈ keep, ∀ j ∈ eligible, j ∉ keep → 2 * error < score center i - score center j)
    (around : ∀ᶠ t in 𝓝 center, (choose t).card = keep.card ∧ topSet eligible (choose t) (score t) ∧
         ∀ i ∈ eligible, |score t i - score center i| ≤ error) :
    (fun t => read (choose t)) =ᶠ[𝓝 center] fun _ => read keep := by
  filter_upwards [around] with t h
  rw [exact_topset_stable eligible keep (choose t) (score center) (score t) error inside h.1.symm h.2.1 gap h.2.2]

/-- A scalar endpoint margin has zero derivative along such a router-only direction. -/
theorem router_only_margin_derivative_zero {I : Type*} [DecidableEq I]
    (eligible keep : Finset I) (score : ℝ → I → ℝ) (choose : ℝ → Finset I)
    (margin : Finset I → ℝ) (center error : ℝ) (inside : keep ⊆ eligible)
    (gap : ∀ i ∈ keep, ∀ j ∈ eligible, j ∉ keep → 2 * error < score center i - score center j)
    (around : ∀ᶠ t in 𝓝 center, (choose t).card = keep.card ∧ topSet eligible (choose t) (score t) ∧
         ∀ i ∈ eligible, |score t i - score center i| ≤ error) :
    HasDerivAt (fun t => margin (choose t)) 0 center := by
  apply (hasDerivAt_const center (margin keep)).congr_of_eventuallyEq
  exact router_only_read_locally_constant eligible keep score choose margin center error inside gap around

end KAM.HardRouterStability
