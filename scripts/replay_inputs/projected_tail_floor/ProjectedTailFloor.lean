import ScheduledProjectedRead
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Finite tail obstruction for a moving slope and a bounded value coordinate.

The result uses scalar path identities, a nonincreasing nonnegative tail
slope, and an upper bound on the value coordinate. A separate comparison
covers one-sided paired energy decay.
-/

noncomputable section

namespace KAM.ProjectedTailFloor

open scoped BigOperators Topology
open Filter

def floorPotential (e y r : ℕ → ℝ) (bound : ℝ) (t : ℕ) : ℝ :=
  e t + r t * y t - bound * r t

/-- The exact potential increment only depends on the slope drop and
the remaining value slack at the post-step state. -/
theorem floor_potential_step (e y r : ℕ → ℝ) (bound : ℝ) (t : ℕ)
    (law : e (t+1) + r t*y (t+1) = e t + r t*y t) :
    floorPotential e y r bound (t+1) =
      floorPotential e y r bound t + (r t-r (t+1))*(bound-y (t+1)) := by
  unfold floorPotential
  nlinarith only [law]

/-- The end potential is the initial potential plus all finite slope-drop terms. -/
theorem floor_potential_tail_telescope (e y r : ℕ → ℝ) (bound : ℝ) (T n : ℕ)
    (law : ∀ t, T ≤ t → e (t+1) + r t*y (t+1) = e t + r t*y t) :
    floorPotential e y r bound (T+n) =
      floorPotential e y r bound T +
        ∑ i ∈ Finset.range n, (r (T+i)-r (T+i+1))*(bound-y (T+i+1)) := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [Nat.add_succ, floor_potential_step e y r bound (T+n) (law _ (Nat.le_add_right _ _)),
        Finset.sum_range_succ, ih]
      ring

/-- A nonnegative, nonincreasing tail slope and an upper-bounded value
give a uniform finite floor for the error coordinate. -/
theorem finite_tail_floor (e y r : ℕ → ℝ) (bound : ℝ) (T n : ℕ)
    (rNonneg : ∀ t, T ≤ t → 0 ≤ r t)
    (rNonincreasing : ∀ t, T ≤ t → r (t+1) ≤ r t)
    (valueBound : ∀ t, T ≤ t → y t ≤ bound)
    (law : ∀ t, T ≤ t → e (t+1) + r t*y (t+1) = e t + r t*y t) :
    e T + r T*y T - bound*r T ≤ e (T+n) := by
  have rises : floorPotential e y r bound T ≤ floorPotential e y r bound (T+n) := by
    rw [floor_potential_tail_telescope e y r bound T n law]
    apply le_add_of_nonneg_right
    apply Finset.sum_nonneg
    intro i _
    exact mul_nonneg (sub_nonneg.mpr (rNonincreasing (T+i) (Nat.le_add_right _ _)))
      (sub_nonneg.mpr (valueBound (T+i+1) (by omega)))
  have upper : floorPotential e y r bound (T+n) ≤ e (T+n) := by
    unfold floorPotential
    have ht : T ≤ T+n := Nat.le_add_right _ _
    nlinarith only [mul_nonneg (rNonneg _ ht) (sub_nonneg.mpr (valueBound _ ht))]
  exact rises.trans upper

/-- Substituting the finish bound gives a residual fraction floor. -/
theorem finite_tail_floor_with_finish_bound (e y r : ℕ → ℝ) (bound regularizer : ℝ) (T n : ℕ)
    (rNonneg : ∀ t, T ≤ t → 0 ≤ r t)
    (rNonincreasing : ∀ t, T ≤ t → r (t+1) ≤ r t)
    (valueBound : ∀ t, T ≤ t → y t ≤ bound)
    (law : ∀ t, T ≤ t → e (t+1) + r t*y (t+1) = e t + r t*y t)
    (finishUpper : bound ≤ e T / Real.sqrt regularizer + y T) :
    e T*(1-r T / Real.sqrt regularizer) ≤ e (T+n) := by
  have scaled := mul_le_mul_of_nonneg_right finishUpper (rNonneg T le_rfl)
  calc
    _ = e T + r T*y T - (e T / Real.sqrt regularizer + y T)*r T := by
      simp only [div_eq_mul_inv]
      ring
    _ ≤ e T + r T*y T - bound*r T := sub_le_sub_left scaled _
    _ ≤ _ := finite_tail_floor e y r bound T n rNonneg rNonincreasing valueBound law

/-- A positive starting error and slope below the finish scale force a
strictly positive uniform tail floor. -/
theorem finite_tail_strictly_positive (e y r : ℕ → ℝ) (bound regularizer : ℝ) (T : ℕ)
    (rNonneg : ∀ t, T ≤ t → 0 ≤ r t)
    (rNonincreasing : ∀ t, T ≤ t → r (t+1) ≤ r t)
    (valueBound : ∀ t, T ≤ t → y t ≤ bound)
    (law : ∀ t, T ≤ t → e (t+1) + r t*y (t+1) = e t + r t*y t)
    (finishUpper : bound ≤ e T / Real.sqrt regularizer + y T)
    (regularizerPositive : 0 < regularizer) (ePositive : 0 < e T) (small : r T < Real.sqrt regularizer) :
    0 < e T*(1-r T / Real.sqrt regularizer) ∧
      ∀ n, e T*(1-r T / Real.sqrt regularizer) ≤ e (T+n) := by
  have ratio : r T / Real.sqrt regularizer < 1 :=
    (div_lt_one (Real.sqrt_pos.2 regularizerPositive)).2 small
  exact ⟨mul_pos ePositive (sub_pos.2 ratio),
    fun n => finite_tail_floor_with_finish_bound e y r bound regularizer T n rNonneg rNonincreasing
      valueBound law finishUpper⟩

/-- The positive floor precludes convergence of the error to zero. -/
theorem finite_tail_floor_prevents_zero_limit (e y r : ℕ → ℝ) (bound regularizer : ℝ) (T : ℕ)
    (rNonneg : ∀ t, T ≤ t → 0 ≤ r t)
    (rNonincreasing : ∀ t, T ≤ t → r (t+1) ≤ r t)
    (valueBound : ∀ t, T ≤ t → y t ≤ bound)
    (law : ∀ t, T ≤ t → e (t+1) + r t*y (t+1) = e t + r t*y t)
    (finishUpper : bound ≤ e T / Real.sqrt regularizer + y T)
    (regularizerPositive : 0 < regularizer) (ePositive : 0 < e T) (small : r T < Real.sqrt regularizer) :
    ¬ Tendsto e atTop (𝓝 0) := by
  obtain ⟨positive, floorAt⟩ := finite_tail_strictly_positive e y r bound regularizer T rNonneg
    rNonincreasing valueBound law finishUpper regularizerPositive ePositive small
  have lower : ∀ᶠ t in atTop, e T*(1-r T / Real.sqrt regularizer) ≤ e t := by
    apply eventually_atTop.2
    refine ⟨T, fun t ht => ?_⟩
    simpa only [Nat.add_sub_of_le ht] using floorAt (t-T)
  intro converges
  exact (not_le_of_gt positive) (ge_of_tendsto converges lower)

section Energy

open KAM.ScheduledProjectedRead

private def comparisonEnergy (start : ℝ) (α : ℕ → ℝ) (n : ℕ) : ℝ :=
  start * ∏ t ∈ Finset.range n, (1-α t)

private theorem comparison_energy_step (start : ℝ) (α : ℕ → ℝ) (n : ℕ) :
    comparisonEnergy start α (n+1) = (1-α n)*comparisonEnergy start α n := by
  simp only [comparisonEnergy, Finset.prod_range_succ]
  ring

private theorem energy_le_comparison (energy α : ℕ → ℝ)
    (atMostOne : ∀ t, α t ≤ 1)
    (recurrence : ∀ t, energy (t+1) ≤ (1-α t)*energy t) (n : ℕ) :
    energy n ≤ comparisonEnergy (energy 0) α n := by
  induction n with
  | zero => simp [comparisonEnergy]
  | succ n ih =>
    rw [comparison_energy_step]
    exact (recurrence n).trans (mul_le_mul_of_nonneg_left ih (sub_nonneg.mpr (atMostOne n)))

/-- A one-sided energy recurrence inherits the exponential product envelope. -/
theorem one_sided_energy_exp_envelope (energy α : ℕ → ℝ)
    (nonnegative : ∀ t, 0 ≤ energy t) (atMostOne : ∀ t, α t ≤ 1)
    (recurrence : ∀ t, energy (t+1) ≤ (1-α t)*energy t) (n : ℕ) :
    energy n ≤ energy 0 * Real.exp (-cumulativeStrength α n) := by
  have bound := finite_residual_exp_envelope (comparisonEnergy (energy 0) α) α
    (comparison_energy_step _ _) atMostOne n
  simp only [comparisonEnergy, Finset.range_zero, Finset.prod_empty, mul_one,
    abs_of_nonneg (nonnegative 0)] at bound
  exact (energy_le_comparison energy α atMostOne recurrence n).trans
    ((le_abs_self _).trans bound)

/-- Divergent accumulated strengths force nonnegative one-sided energy to zero. -/
theorem one_sided_energy_converges (energy α : ℕ → ℝ)
    (nonnegative : ∀ t, 0 ≤ energy t) (atMostOne : ∀ t, α t ≤ 1)
    (recurrence : ∀ t, energy (t+1) ≤ (1-α t)*energy t)
    (diverges : Tendsto (cumulativeStrength α) atTop atTop) :
    Tendsto energy atTop (𝓝 0) := by
  have upper := residual_converges_of_cumulative_divergence (comparisonEnergy (energy 0) α) α
    (comparison_energy_step _ _) atMostOne diverges
  exact squeeze_zero nonnegative (energy_le_comparison energy α atMostOne recurrence) upper

end Energy

end KAM.ProjectedTailFloor
