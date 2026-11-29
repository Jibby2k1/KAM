import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Lattice.Fold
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


section Sharpness

/-- Opposite perturbations attain the two-score error limit exactly. -/
theorem two_score_gap_erosion_attained (winner loser error : ℝ) (nonneg : 0 ≤ error) :
    |(winner - error) - winner| = error ∧ |(loser + error) - loser| = error ∧
      (winner - error) - (loser + error) = (winner - loser) - 2 * error := by
  refine ⟨?_, ?_, ?_⟩
  · rw [sub_right_comm, sub_self, zero_sub, abs_neg, abs_of_nonneg nonneg]
  · rw [add_sub_cancel_left, abs_of_nonneg nonneg]
  · ring

/-- Below the strict certificate there are admissible perturbations that reverse the winner. -/
theorem two_score_can_flip (winner loser error : ℝ) (nonneg : 0 ≤ error)
    (gap : winner - loser < 2 * error) :
    ∃ score₁ score₂ : ℝ, |score₁ - winner| ≤ error ∧ |score₂ - loser| ≤ error ∧ score₁ < score₂ := by
  obtain ⟨bound₁, bound₂, decr⟩ := two_score_gap_erosion_attained winner loser error nonneg
  refine ⟨winner - error, loser + error, bound₁.le, bound₂.le, ?_⟩
  linarith

/-- At the boundary the same admissible perturbations can make the candidates tie. -/
theorem two_score_can_tie (winner loser error : ℝ) (nonneg : 0 ≤ error)
    (gap : winner - loser = 2 * error) :
    ∃ score : ℝ, |score - winner| ≤ error ∧ |score - loser| ≤ error := by
  obtain ⟨bound₁, bound₂, decr⟩ := two_score_gap_erosion_attained winner loser error nonneg
  have same : winner - error = loser + error := by linarith
  refine ⟨winner - error, bound₁.le, ?_⟩
  rw [same]
  exact bound₂.le

/-- With scores `t` and zero, a fixed tie-break chooses the first read at zero. -/
noncomputable def twoKeyRead (first second t : ℝ) : ℝ :=
  if 0 ≤ t then first else second

/-- Strictly positive input radii contain a score perturbation causing the full output jump. -/
theorem two_key_jump_arbitrarily_close (first second radius : ℝ) (positive : 0 < radius) :
    ∃ t : ℝ, |t| < radius ∧ |twoKeyRead first second t - twoKeyRead first second 0| =
      |second - first| := by
  refine ⟨-(radius / 2), ?_, ?_⟩
  · rw [abs_neg, abs_of_nonneg (by positivity)]
    linarith
  · have negative : ¬ 0 ≤ -(radius / 2) := by linarith
    simp [twoKeyRead, negative]

/-- A hard read at a tie is discontinuous whenever its candidate outputs differ. -/
theorem two_key_not_continuous_at_tie (first second : ℝ) (different : first ≠ second) :
    ¬ ContinuousAt (twoKeyRead first second) 0 := by
  intro continuous
  have positive : 0 < |second - first| := abs_pos.mpr (sub_ne_zero.mpr different.symm)
  obtain ⟨radius, hr, bound⟩ := (Metric.continuousAt_iff.mp continuous) |second - first| positive
  obtain ⟨t, ht, jump⟩ := two_key_jump_arbitrarily_close first second radius hr
  have near : dist t 0 < radius := by simpa [Real.dist_eq] using ht
  have out := bound near
  rw [Real.dist_eq, jump] at out
  exact (lt_irrefl _) out

/-- Exact two-key softmax applied to scalar projected values at a signed score gap. -/
noncomputable def twoKeySoftRead (first second gap : ℝ) : ℝ :=
  second + (first - second) / (1 + Real.exp (-gap))

/-- The gradient at a tie is one quarter of the difference between the candidate values. -/
theorem two_key_soft_read_derivative (first second gap : ℝ) :
    HasDerivAt (twoKeySoftRead first second)
      ((first - second) * Real.exp (-gap) / (1 + Real.exp (-gap)) ^ 2) gap := by
  have hexp := (Real.hasDerivAt_exp (-gap)).comp gap (hasDerivAt_id gap).neg
  have den := (hasDerivAt_const gap (1 : ℝ)).add hexp
  have positive : 0 < 1 + Real.exp (-gap) := by positivity
  have h := (hasDerivAt_const gap second).add
    ((hasDerivAt_const gap (first-second)).div den positive.ne')
  convert h using 1
  simp only [Pi.add_apply, Function.comp_apply]
  ring

theorem two_key_soft_read_derivative_at_tie (first second : ℝ) :
    HasDerivAt (twoKeySoftRead first second) ((first - second) / 4) 0 := by
  have h := two_key_soft_read_derivative first second 0
  simp only [neg_zero, Real.exp_zero, mul_one] at h
  norm_num at h
  exact h

/-- The soft read differs from the hard read by exactly the rejected probability times the value gap. -/
theorem two_key_soft_hard_error (first second gap : ℝ) :
    |twoKeySoftRead first second gap - twoKeyRead first second gap| =
      |first - second| / (1 + Real.exp |gap|) := by
  by_cases positive : 0 ≤ gap
  · have expPos := Real.exp_pos gap
    have denPos : 0 < 1 + Real.exp gap := by linarith
    have posInv : 0 < 1 + (Real.exp gap)⁻¹ := by positivity
    have exactError : twoKeySoftRead first second gap - twoKeyRead first second gap =
        (second - first) / (1 + Real.exp gap) := by
      simp only [twoKeySoftRead, twoKeyRead, if_pos positive, Real.exp_neg]
      field_simp [expPos.ne', denPos.ne', posInv.ne']
      ring
    rw [exactError, abs_of_nonneg positive, abs_div, abs_sub_comm, abs_of_pos denPos]
  · have exactError : twoKeySoftRead first second gap - twoKeyRead first second gap =
        (first - second) / (1 + Real.exp (-gap)) := by
      simp [twoKeySoftRead, twoKeyRead, positive]
    have denPos : 0 < 1 + Real.exp (-gap) := by positivity
    rw [exactError, abs_of_nonpos (le_of_not_ge positive), abs_div, abs_of_pos denPos]

/-- Away from ties, the discrepancy decays at least exponentially in the absolute gap. -/
theorem two_key_soft_hard_exponential_bound (first second gap : ℝ) :
    |twoKeySoftRead first second gap - twoKeyRead first second gap| ≤
      |first - second| * Real.exp (-|gap|) := by
  rw [two_key_soft_hard_error, Real.exp_neg, ← div_eq_mul_inv]
  apply div_le_div_of_nonneg_left (abs_nonneg _) (Real.exp_pos _)
  linarith

end Sharpness

section VectorPerturbations

open scoped InnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A dot score changes by at most the first-order query and key drift plus their product. -/
theorem dot_score_drift (q q' k k' : E) :
    |⟪q', k'⟫_ℝ - ⟪q, k⟫_ℝ| ≤
      ‖q' - q‖ * (‖k‖ + ‖k' - k‖) + ‖q‖ * ‖k' - k‖ := by
  have expand : ⟪q', k'⟫_ℝ - ⟪q, k⟫_ℝ =
      ⟪q' - q, k'⟫_ℝ + ⟪q, k' - k⟫_ℝ := by
    rw [inner_sub_left, inner_sub_right]
    ring
  have normK : ‖k'‖ ≤ ‖k‖ + ‖k' - k‖ := calc
    ‖k'‖ = ‖k + (k' - k)‖ := by rw [add_sub_cancel]
    _ ≤ _ := norm_add_le _ _
  calc
    _ = |⟪q' - q, k'⟫_ℝ + ⟪q, k' - k⟫_ℝ| := by rw [expand]
    _ ≤ |⟪q' - q, k'⟫_ℝ| + |⟪q, k' - k⟫_ℝ| := abs_add_le _ _
    _ ≤ ‖q' - q‖ * ‖k'‖ + ‖q‖ * ‖k' - k‖ :=
      add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _)
    _ ≤ _ := add_le_add_right (mul_le_mul_of_nonneg_left normK (norm_nonneg _)) _

/-- Max-pooling a nonempty fixed set of proxies adds no factor to a uniform error bound. -/
theorem max_proxy_score_drift {P : Type*} (proxies : Finset P) (nonempty : proxies.Nonempty)
    (before after : P → ℝ) (error : ℝ)
    (bounded : ∀ p ∈ proxies, |after p - before p| ≤ error) :
    |proxies.sup' nonempty after - proxies.sup' nonempty before| ≤ error := by
  apply abs_sub_le_iff.mpr
  constructor
  · have le : proxies.sup' nonempty after ≤ proxies.sup' nonempty before + error :=
      (Finset.sup'_le_iff nonempty after).mpr (fun p hp => by
        linarith [(abs_sub_le_iff.mp (bounded p hp)).1, Finset.le_sup' before hp])
    linarith
  · have le : proxies.sup' nonempty before ≤ proxies.sup' nonempty after + error :=
      (Finset.sup'_le_iff nonempty before).mpr (fun p hp => by
        linarith [(abs_sub_le_iff.mp (bounded p hp)).2, Finset.le_sup' after hp])
    linarith

/-- An explicit bound from the query and key norms certifies a grouped dot router. -/
theorem exact_topset_stable_of_vector_drift {I P : Type*} [DecidableEq I]
    (eligible keep candidate : Finset I) (proxies : Finset P) (nonempty : proxies.Nonempty)
    (q q' : E) (key key' : I → P → E) (keyRadius keyDrift queryDrift : ℝ)
    (qBound : ‖q' - q‖ ≤ queryDrift)
    (kBound : ∀ block ∈ eligible, ∀ p ∈ proxies, ‖key block p‖ ≤ keyRadius)
    (drift : ∀ block ∈ eligible, ∀ p ∈ proxies, ‖key' block p - key block p‖ ≤ keyDrift)
    (inside : keep ⊆ eligible) (size : keep.card = candidate.card)
    (chosen : topSet eligible candidate (fun b => proxies.sup' nonempty (fun p => ⟪q', key' b p⟫_ℝ)))
    (gap : ∀ i ∈ keep, ∀ j ∈ eligible, j ∉ keep →
      2 * (queryDrift * (keyRadius + keyDrift) + ‖q‖ * keyDrift) <
        proxies.sup' nonempty (fun p => ⟪q, key i p⟫_ℝ) -
        proxies.sup' nonempty (fun p => ⟪q, key j p⟫_ℝ)) :
    candidate = keep := by
  apply exact_topset_stable eligible keep candidate
    (fun b => proxies.sup' nonempty (fun p => ⟪q, key b p⟫_ℝ))
    (fun b => proxies.sup' nonempty (fun p => ⟪q', key' b p⟫_ℝ))
    _ inside size chosen gap
  intro b hb
  apply max_proxy_score_drift
  intro p hp
  refine (dot_score_drift _ _ _ _).trans (add_le_add ?_ ?_)
  · exact mul_le_mul qBound (add_le_add (kBound b hb p hp) (drift b hb p hp))
      (add_nonneg (norm_nonneg _) (norm_nonneg _)) ((norm_nonneg _).trans qBound)
  · exact mul_le_mul_of_nonneg_left (drift b hb p hp) (norm_nonneg _)

end VectorPerturbations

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
