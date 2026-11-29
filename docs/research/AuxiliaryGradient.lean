import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Topology.Algebra.InfiniteSum.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
### A sufficient condition for an auxiliary gradient to preserve local descent

The bound assumes a quadratic upper model for the task loss along the proposed
step. It describes an ordinary gradient step in a real inner product space.
-/

namespace KAM.AuxiliaryGradient

open scoped BigOperators InnerProductSpace Topology
open Filter

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The main loss's linearized progress along the combined descent direction. -/
theorem combined_directional_progress (task route : E) (weight : ℝ) :
    ⟪task, task + weight • route⟫_ℝ = ‖task‖ ^ 2 + weight * ⟪task, route⟫_ℝ := by
  rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq]

/-- An opposed route gradient can nullify the direction when scaled to the
    negative task gradient. -/
theorem opposing_gradient_can_cancel (task : E) (weight : ℝ) (nonzero : weight ≠ 0) :
    ∃ route : E, task + weight • route = 0 := by
  refine ⟨(-(weight⁻¹)) • task, ?_⟩
  rw [smul_smul, mul_neg, mul_inv_cancel₀ nonzero, neg_smul, one_smul, add_neg_cancel]

/-- The first-order gain must exceed the possible curvature penalty for this step. -/
theorem auxiliary_step_decreases_task (loss : E → ℝ) (x task route : E) (weight rate curvature : ℝ)
    (positive : 0 < rate)
    (model : let d := (-rate) • (task + weight • route)
      loss (x+d) ≤ loss x + ⟪task, d⟫_ℝ + curvature / 2 * ‖d‖ ^ 2)
    (margin : curvature * rate * ‖task + weight • route‖ ^ 2 <
      2 * (‖task‖ ^ 2 + weight * ⟪task, route⟫_ℝ)) :
    loss (x + (-rate) • (task + weight • route)) < loss x := by
  dsimp at model
  rw [real_inner_smul_right, combined_directional_progress, norm_smul, Real.norm_eq_abs,
    abs_neg, abs_of_pos positive] at model
  nlinarith [mul_lt_mul_of_pos_left margin positive]

/-- Remove an opposing component from a proposed auxiliary update. -/
noncomputable def protectDirection (task update : E) : E :=
  if ⟪task, update⟫_ℝ < 0 then update - (⟪task, update⟫_ℝ / ‖task‖ ^ 2) • task else update

theorem compatible_update_unchanged (task update : E) (compatible : 0 ≤ ⟪task, update⟫_ℝ) :
    protectDirection task update = update := by
  simp [protectDirection, not_lt.mpr compatible]

theorem conflicting_update_becomes_orthogonal (task update : E) (conflict : ⟪task, update⟫_ℝ < 0) :
    ⟪task, protectDirection task update⟫_ℝ = 0 := by
  have nonzero : task ≠ 0 := by
    rintro rfl
    simp at conflict
  have square : ‖task‖ ^ 2 ≠ 0 := pow_ne_zero _ (norm_ne_zero_iff.mpr nonzero)
  rw [protectDirection, if_pos conflict, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
    div_mul_cancel₀ _ square, sub_self]

/-- The projection preserves at least the base update's first-order task gain,
    irrespective of how the base and auxiliary directions were proposed. -/
theorem protected_update_preserves_base_progress (task base update : E) (weight : ℝ) (positive : 0 ≤ weight) :
    ⟪task, base⟫_ℝ ≤ ⟪task, base + weight • protectDirection task update⟫_ℝ := by
  have alignment : 0 ≤ ⟪task, protectDirection task update⟫_ℝ := by
    by_cases conflict : ⟪task, update⟫_ℝ < 0
    · simp [conflicting_update_becomes_orthogonal task update conflict]
    · rw [compatible_update_unchanged task update (not_lt.mp conflict)]
      exact not_lt.mp conflict
  rw [inner_add_right, real_inner_smul_right]
  exact le_add_of_nonneg_right (mul_nonneg positive alignment)

/-- Projecting the auxiliary update onto the compatible half-space cannot increase its norm. -/
theorem protected_update_norm_nonincreasing (task update : E) :
    ‖protectDirection task update‖ ≤ ‖update‖ := by
  by_cases conflict : ⟪task, update⟫_ℝ < 0
  · have nonzero : task ≠ 0 := by
      rintro rfl
      simp at conflict
    have square : ‖task‖ ^ 2 ≠ 0 := pow_ne_zero _ (norm_ne_zero_iff.mpr nonzero)
    let c := ⟪task, update⟫_ℝ / ‖task‖ ^ 2
    have c_def : c * ‖task‖ ^ 2 = ⟪task, update⟫_ℝ := div_mul_cancel₀ _ square
    have difference : ‖protectDirection task update‖ ^ 2 = ‖update‖ ^ 2 - (c * ‖task‖) ^ 2 := by
      rw [protectDirection, if_pos conflict]
      change ‖update - c • task‖ ^ 2 = _
      rw [norm_sub_sq_real, real_inner_smul_right, real_inner_comm task update, ← c_def,
        norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
      ring
    nlinarith [norm_nonneg (protectDirection task update), norm_nonneg update, sq_nonneg (c * ‖task‖)]
  · rw [compatible_update_unchanged task update (not_lt.mp conflict)]

/-- Limit a compatible auxiliary update to a multiple of the task gradient norm. -/
noncomputable def clippedDirection (task update : E) (ratio : ℝ) : E :=
  let safe := protectDirection task update
  if ‖safe‖ ≤ ratio * ‖task‖ then safe else ((ratio * ‖task‖) / ‖safe‖) • safe

theorem clipped_direction_is_bounded (task update : E) (ratio : ℝ) (nonnegative : 0 ≤ ratio) :
    ‖clippedDirection task update ratio‖ ≤ ratio * ‖task‖ := by
  unfold clippedDirection
  dsimp only
  split
  · assumption
  · rename_i exceeded
    have bound := mul_nonneg nonnegative (norm_nonneg task)
    have positive := lt_of_le_of_lt bound (lt_of_not_ge exceeded)
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg bound positive.le),
      div_mul_cancel₀ _ positive.ne']

theorem clipped_direction_is_compatible (task update : E) (ratio : ℝ) (nonnegative : 0 ≤ ratio) :
    0 ≤ ⟪task, clippedDirection task update ratio⟫_ℝ := by
  have compatible : 0 ≤ ⟪task, protectDirection task update⟫_ℝ := by
    simpa using protected_update_preserves_base_progress task 0 update 1 zero_le_one
  unfold clippedDirection
  dsimp only
  split
  · exact compatible
  · rw [real_inner_smul_right]
    exact mul_nonneg (div_nonneg (mul_nonneg nonnegative (norm_nonneg _)) (norm_nonneg _)) compatible

/-- A clipped compatible auxiliary step decreases the smooth task loss by a gradient-norm budget. -/
theorem clipped_auxiliary_step (loss : E → ℝ) (x task proposal : E) (ratio rate curvature : ℝ)
    (nonnegativeRatio : 0 ≤ ratio) (nonnegativeCurvature : 0 ≤ curvature) (positiveRate : 0 < rate)
    (smallRate : curvature * rate * (1 + ratio) ^ 2 ≤ 1)
    (model : let d := (-rate) • (task + clippedDirection task proposal ratio)
      loss (x + d) ≤ loss x + ⟪task, d⟫_ℝ + curvature / 2 * ‖d‖ ^ 2) :
    loss (x + (-rate) • (task + clippedDirection task proposal ratio)) + rate / 2 * ‖task‖ ^ 2 ≤ loss x := by
  let safe := clippedDirection task proposal ratio
  have radius := clipped_direction_is_bounded task proposal ratio nonnegativeRatio
  have alignment := clipped_direction_is_compatible task proposal ratio nonnegativeRatio
  have directionBound : ‖task + safe‖ ≤ (1 + ratio) * ‖task‖ := by
    calc
      _ ≤ ‖task‖ + ‖safe‖ := norm_add_le _ _
      _ ≤ _ := by unfold safe; linarith
  have squareBound : ‖task + safe‖ ^ 2 ≤ (1 + ratio) ^ 2 * ‖task‖ ^ 2 := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (norm_nonneg _) directionBound 2
  have model' : loss (x + (-rate) • (task + safe)) ≤
      loss x + (-rate) * (‖task‖ ^ 2 + ⟪task, safe⟫_ℝ) + curvature / 2 * (rate * ‖task + safe‖) ^ 2 := by
    simpa only [safe, real_inner_smul_right, inner_add_right, real_inner_self_eq_norm_sq,
      norm_smul, Real.norm_eq_abs, abs_neg, abs_of_pos positiveRate] using model
  have twoNonnegative : (0 : ℝ) ≤ 2 := by norm_num
  have curvatureBudget := mul_le_mul_of_nonneg_left squareBound
    (mul_nonneg (div_nonneg nonnegativeCurvature twoNonnegative) (sq_nonneg rate))
  have timeBudget := mul_le_mul_of_nonneg_left smallRate
    (mul_nonneg (div_nonneg positiveRate.le twoNonnegative) (sq_nonneg ‖task‖))
  have penalty : curvature / 2 * (rate * ‖task + safe‖) ^ 2 ≤ rate / 2 * ‖task‖ ^ 2 := by
    calc
      _ = (curvature / 2 * rate ^ 2) * ‖task + safe‖ ^ 2 := by ring
      _ ≤ (curvature / 2 * rate ^ 2) * ((1 + ratio) ^ 2 * ‖task‖ ^ 2) := curvatureBudget
      _ = (rate / 2 * ‖task‖ ^ 2) * (curvature * rate * (1 + ratio) ^ 2) := by ring
      _ ≤ _ := by simpa only [mul_one] using timeBudget
  have auxiliaryBudget := mul_nonneg positiveRate.le alignment
  change loss (x + (-rate) • (task + safe)) + rate / 2 * ‖task‖ ^ 2 ≤ loss x
  change 0 ≤ rate * ⟪task, safe⟫_ℝ at auxiliaryBudget
  nlinarith [penalty, auxiliaryBudget]

/-- Repeated certified decreases telescope. -/
theorem accumulated_progress (loss energy : ℕ → ℝ) (step : ℝ)
    (descent : ∀ i, loss (i + 1) + step * energy i ≤ loss i) (n : ℕ) :
    step * (∑ i ∈ Finset.range n, energy i) ≤ loss 0 - loss n := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [Finset.sum_range_succ, mul_add]
      linarith [descent n]

/-- A best iterate has an inverse-step bound on its squared task gradient. -/
theorem best_iterate_gradient_bound (loss energy : ℕ → ℝ) (step lower : ℝ) (positive : 0 < step)
    (bounded : ∀ i, lower ≤ loss i)
    (descent : ∀ i, loss (i + 1) + step * energy i ≤ loss i) (n : ℕ) (nonempty : 0 < n) :
    ∃ i < n, energy i ≤ (loss 0 - lower) / (step * n) := by
  have hn : (0 : ℝ) < n := by exact_mod_cast nonempty
  by_contra! allLarge
  let average := (loss 0 - lower) / (step * n)
  have total : (∑ _i ∈ Finset.range n, average) < ∑ i ∈ Finset.range n, energy i := by
    exact Finset.sum_lt_sum_of_nonempty ⟨0, Finset.mem_range.mpr nonempty⟩
      (fun i hi => allLarge i (Finset.mem_range.mp hi))
  have normalized : step * (∑ _i ∈ Finset.range n, average) = loss 0 - lower := by
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul, average]
    field_simp [positive.ne', hn.ne']
  have contradiction := mul_lt_mul_of_pos_left total positive
  rw [normalized] at contradiction
  exact (not_lt_of_ge ((accumulated_progress loss energy step descent n).trans (by linarith [bounded n]))) contradiction

/-- All squared task gradients tend to zero under a common positive descent budget. -/
theorem trajectory_gradient_tends_to_zero (loss energy : ℕ → ℝ) (step lower : ℝ) (positive : 0 < step)
    (bounded : ∀ i, lower ≤ loss i) (nonnegative : ∀ i, 0 ≤ energy i)
    (descent : ∀ i, loss (i + 1) + step * energy i ≤ loss i) : Tendsto energy atTop (𝓝 0) := by
  have summable : Summable energy := summable_of_sum_range_le (c := (loss 0 - lower) / step) nonnegative
    (fun n => (le_div_iff₀ positive).mpr (by
      rw [mul_comm]
      exact (accumulated_progress loss energy step descent n).trans (by linarith [bounded n])))
  exact summable.tendsto_atTop_zero

/-- The actual repeated clipped update inherits the rate and stationarity guarantees. -/
theorem clipped_training_convergence (loss : E → ℝ) (state task proposal : ℕ → E)
    (ratio rate curvature lower : ℝ) (ratioNonnegative : 0 ≤ ratio)
    (curvatureNonnegative : 0 ≤ curvature) (positiveRate : 0 < rate)
    (smallRate : curvature * rate * (1 + ratio) ^ 2 ≤ 1)
    (bounded : ∀ i, lower ≤ loss (state i))
    (advance : ∀ i, state (i + 1) = state i +
      (-rate) • (task i + clippedDirection (task i) (proposal i) ratio))
    (model : ∀ i, let d := (-rate) • (task i + clippedDirection (task i) (proposal i) ratio)
      loss (state i + d) ≤ loss (state i) + ⟪task i, d⟫_ℝ + curvature / 2 * ‖d‖ ^ 2) :
    Tendsto (fun i => ‖task i‖ ^ 2) atTop (𝓝 0) ∧
      ∀ n > 0, ∃ i < n, ‖task i‖ ^ 2 ≤ (loss (state 0) - lower) / ((rate / 2) * n) := by
  have step : ∀ i, loss (state (i + 1)) + rate / 2 * ‖task i‖ ^ 2 ≤ loss (state i) := by
    intro i
    rw [advance i]
    exact clipped_auxiliary_step loss (state i) (task i) (proposal i) ratio rate curvature
      ratioNonnegative curvatureNonnegative positiveRate smallRate (model i)
  have positive : 0 < rate / 2 := half_pos positiveRate
  constructor
  · exact trajectory_gradient_tends_to_zero (fun i => loss (state i)) (fun i => ‖task i‖ ^ 2)
      (rate / 2) lower positive bounded (fun i => sq_nonneg _) step
  · intro n hn
    exact best_iterate_gradient_bound (fun i => loss (state i)) (fun i => ‖task i‖ ^ 2)
      (rate / 2) lower positive bounded step n hn

end KAM.AuxiliaryGradient
