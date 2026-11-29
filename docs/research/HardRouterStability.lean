import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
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

/-- The derivative of a strict best-head objective uses only selected head losses. -/
theorem strict_best_head_sum_derivative {H : Type*} [DecidableEq H]
    (eligible keep : Finset H) (loss : ℝ → H → ℝ) (choose : ℝ → Finset H)
    (slope : H → ℝ) (center error : ℝ) (inside : keep ⊆ eligible)
    (gap : ∀ i ∈ keep, ∀ j ∈ eligible, j ∉ keep → 2 * error < loss center j - loss center i)
    (around : ∀ᶠ t in 𝓝 center, (choose t).card = keep.card ∧ topSet eligible (choose t) (fun i => -loss t i) ∧
         ∀ i ∈ eligible, |loss t i - loss center i| ≤ error)
    (differentiable : ∀ i ∈ keep, HasDerivAt (fun t => loss t i) (slope i) center) :
    HasDerivAt (fun t => ∑ i ∈ choose t, loss t i) (∑ i ∈ keep, slope i) center := by
  apply (HasDerivAt.fun_sum differentiable).congr_of_eventuallyEq
  filter_upwards [around] with t h
  have scoreGap : ∀ i ∈ keep, ∀ j ∈ eligible, j ∉ keep → 2 * error < -loss center i - (-loss center j) := by
    intro i hi j hj outside
    linarith [gap i hi j hj outside]
  have scoreBound : ∀ i ∈ eligible, |(-loss t i) - (-loss center i)| ≤ error := by
    intro i hi
    rw [neg_sub_neg, abs_sub_comm]
    exact h.2.2 i hi
  rw [exact_topset_stable eligible keep (choose t) (fun i => -loss center i) (fun i => -loss t i)
    error inside h.1.symm h.2.1 scoreGap scoreBound]

/-- An independently improving selected set can stay selected for every update. -/
theorem strict_best_head_set_persists {H : Type*} [DecidableEq H]
    (eligible keep : Finset H) (loss : ℕ → H → ℝ) (choose : ℕ → Finset H)
    (inside : keep ⊆ eligible) (size : ∀ n, (choose n).card = keep.card)
    (picks : ∀ n, topSet eligible (choose n) (fun i => -loss n i))
    (initial : ∀ i ∈ keep, ∀ j ∈ eligible, j ∉ keep → loss 0 i < loss 0 j)
    (selectedProgress : ∀ n i, i ∈ choose n → loss (n+1) i ≤ loss n i)
    (unselectedProgress : ∀ n j, j ∉ choose n → loss n j ≤ loss (n+1) j) :
    ∀ n, choose n = keep := by
  have identify (n : ℕ) (strict : ∀ i ∈ keep, ∀ j ∈ eligible, j ∉ keep → loss n i < loss n j) :
      choose n = keep := by
    apply exact_topset_stable eligible keep (choose n) (fun i => -loss n i) (fun i => -loss n i)
      0 inside (size n).symm (picks n)
    · intro i hi j hj outside
      linarith [strict i hi j hj outside]
    · simp
  have invariant : ∀ n i, i ∈ keep → ∀ j ∈ eligible, j ∉ keep → loss n i < loss n j := by
    intro n
    induction n with
    | zero => exact initial
    | succ n ih =>
      intro i hi j hj outside
      have same := identify n ih
      have iSelected : i ∈ choose n := same.symm ▸ hi
      have jOmitted : j ∉ choose n := same.symm ▸ outside
      exact (selectedProgress n i iSelected).trans_lt ((ih i hi j hj outside).trans_le (unselectedProgress n j jOmitted))
  exact fun n => identify n (invariant n)

end KAM.HardRouterStability
