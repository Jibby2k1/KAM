import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
### A scale-normalized top-k boundary margin

The margin uses the gap across the selection boundary divided by the score
span with a positive floor. The proofs use exact arithmetic. The floor gives
a finite expression at zero span. A positive rescaling is exactly invariant
when the floor is rescaled too or when neither floor is active.

A finite-sum bound turns the squared hinge into a bound on the number of rows
whose margin misses its target by a stated amount. The bound needs no
assumptions about how a model was trained.
-/

namespace KAM.NormalizedRouteMargin

open scoped BigOperators

noncomputable def normalizedGap (lo hi inside outside floor : ℝ) : ℝ :=
  (inside - outside) / max (hi - lo) floor

noncomputable def squaredDeficit (target margin : ℝ) : ℝ :=
  (max (target - margin) 0)^2

/-- Any additive shift of the actual scores cancels, even when the floor is active. -/
theorem common_shift_invariant (lo hi inside outside floor c : ℝ) :
    normalizedGap (lo+c) (hi+c) (inside+c) (outside+c) floor =
      normalizedGap lo hi inside outside floor := by
  unfold normalizedGap
  have h₁ : hi+c-(lo+c) = hi-lo := by ring
  have h₂ : inside+c-(outside+c) = inside-outside := by ring
  rw [h₁, h₂]

/-- The normalized gap is invariant if the dimensioned floor scales with the scores. -/
theorem common_rescale_with_floor
    (lo hi inside outside floor a : ℝ) (ha : 0 < a) :
    normalizedGap (a*lo) (a*hi) (a*inside) (a*outside) (a*floor) =
      normalizedGap lo hi inside outside floor := by
  unfold normalizedGap
  have h₁ : a*hi-a*lo = a*(hi-lo) := by ring
  have h₂ : a*inside-a*outside = a*(inside-outside) := by ring
  rw [h₁, h₂, ← mul_max_of_nonneg _ _ ha.le, mul_div_mul_left _ _ (ne_of_gt ha)]

/-- A fixed floor gives scale invariance when it is inactive at both scales. -/
theorem common_rescale_above_floor
    (lo hi inside outside floor a : ℝ) (ha : 0 < a)
    (before : floor ≤ hi-lo) (after : floor ≤ a*(hi-lo)) :
    normalizedGap (a*lo) (a*hi) (a*inside) (a*outside) floor =
      normalizedGap lo hi inside outside floor := by
  unfold normalizedGap
  have h₁ : a*hi-a*lo = a*(hi-lo) := by ring
  have h₂ : a*inside-a*outside = a*(inside-outside) := by ring
  rw [h₁, h₂, max_eq_left after, max_eq_left before,
    mul_div_mul_left _ _ (ne_of_gt ha)]

/-- Rescaling can change a normalized gap when a fixed floor is active. -/
theorem fixed_floor_scaling_counterexample :
    normalizedGap 0 1 1 0 2 ≠ normalizedGap 0 2 2 0 2 := by
  norm_num [normalizedGap, max_def]

/-- The normalized gap is at most one when the boundary lies inside the score span. -/
theorem normalized_gap_unit_interval
    (lo hi inside outside floor : ℝ) (hf : 0 < floor)
    (hlo : lo ≤ outside) (horder : outside ≤ inside) (hhi : inside ≤ hi) :
    0 ≤ normalizedGap lo hi inside outside floor ∧
      normalizedGap lo hi inside outside floor ≤ 1 := by
  have hd : 0 < max (hi-lo) floor := lt_of_lt_of_le hf (le_max_right _ _)
  refine ⟨div_nonneg (sub_nonneg.mpr horder) hd.le, (div_le_iff₀ hd).mpr ?_⟩
  rw [one_mul]
  exact le_trans (by linarith) (le_max_left _ _)

/-- A strict normalized budget preserves all crossings between kept and excluded IDs.
The same score scale is used for the cutoff gap and the displacement span. -/
theorem strict_boundary_preserved {I : Type*} (reference changed : I → ℝ)
    (keep eligible : Set I) (lo hi inside outside floor errLo errHi : ℝ)
    (hf : 0 < floor)
    (gap : ∀ i ∈ keep, ∀ j ∈ eligible, j ∉ keep → inside-outside ≤ reference i-reference j)
    (hlo : ∀ i ∈ eligible, errLo ≤ changed i-reference i)
    (hhi : ∀ i ∈ eligible, changed i-reference i ≤ errHi)
    (included : keep ⊆ eligible)
    (budget : (errHi-errLo) / max (hi-lo) floor < normalizedGap lo hi inside outside floor) :
    ∀ i ∈ keep, ∀ j ∈ eligible, j ∉ keep → changed j < changed i := by
  have hd : 0 < max (hi-lo) floor := lt_of_lt_of_le hf (le_max_right _ _)
  unfold normalizedGap at budget
  have hb : errHi-errLo < inside-outside := (div_lt_div_iff_of_pos_right hd).mp budget
  intro i hi' j hj hn
  have h₁ := gap i hi' j hj hn
  have h₂ := hlo i (included hi')
  have h₃ := hhi j hj
  linarith

/-- Strict ordering against every independently bounded pair of additive errors
holds exactly below half of the raw boundary gap. Equality admits a tie. -/
theorem strict_pair_order_iff_twice_budget_lt_gap
    (inside outside budget : ℝ) (hb : 0 ≤ budget) :
    (∀ dx dy : ℝ, |dx| ≤ budget → |dy| ≤ budget → outside + dy < inside + dx) ↔
      2 * budget < inside - outside := by
  constructor
  · intro h
    have extreme := h (-budget) budget (by simp [abs_of_nonneg hb])
      (by simp [abs_of_nonneg hb])
    linarith
  · intro h dx dy hx hy
    have low := (abs_le.mp hx).1
    have high := (abs_le.mp hy).2
    linarith

/-- Valid score ranges can have a larger normalized margin and still reverse
under a fixed additive budget that preserves the pair with smaller margin. -/
theorem higher_normalized_gap_does_not_certify_absolute_pair_order :
    normalizedGap 0 20 3 1 (1/10) < normalizedGap 0 1 (3/4) (1/4) (1/10) ∧
    (∀ dx dy : ℝ, |dx| ≤ 3/10 → |dy| ≤ 3/10 → (1 : ℝ) + dy < 3 + dx) ∧
    (3/4 : ℝ) - 3/10 < 1/4 + 3/10 := by
  refine ⟨?_, ?_, by norm_num⟩
  · norm_num [normalizedGap, max_def]
  · exact (strict_pair_order_iff_twice_budget_lt_gap 3 1 (3/10) (by norm_num)).2 (by norm_num)

/-- A row short of the margin target by at least r incurs squared penalty at least r². -/
theorem squared_deficit_of_shortfall
    {target margin r : ℝ} (hr : 0 ≤ r) (bad : margin ≤ target-r) :
    r^2 ≤ squaredDeficit target margin := by
  unfold squaredDeficit
  have h : r ≤ max (target-margin) 0 := le_trans (by linarith) (le_max_left _ _)
  have h' : 0 ≤ max (target-margin) 0 := le_max_right _ _
  exact pow_le_pow_left₀ hr h 2

/-- The finite squared-hinge budget bounds every low-margin tail count.
Rows with unchanged routing can also have small margins. This statement concerns
margin deficits on the measured panel and does not infer observed route flips. -/
theorem low_margin_count_bound {I : Type*} (rows : Finset I) (margin : I → ℝ)
    (target r : ℝ) (hr : 0 ≤ r) :
    ((rows.filter fun i => margin i ≤ target-r).card : ℝ) * r^2 ≤
      ∑ i ∈ rows, squaredDeficit target (margin i) := by
  classical
  let bad := rows.filter fun i => margin i ≤ target-r
  change (bad.card : ℝ)*r^2 ≤ _
  calc
    (bad.card : ℝ)*r^2 = ∑ _i ∈ bad, r^2 := by simp
    _ ≤ ∑ i ∈ bad, squaredDeficit target (margin i) := by
      apply Finset.sum_le_sum
      intro i hi
      exact squared_deficit_of_shortfall hr (Finset.mem_filter.mp hi).2
    _ ≤ ∑ i ∈ rows, squaredDeficit target (margin i) := by
      apply Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
      intro i _ _
      exact sq_nonneg _

end KAM.NormalizedRouteMargin
