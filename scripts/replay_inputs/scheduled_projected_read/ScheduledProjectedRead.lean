import ProjectedReadDrift
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp

/-!
Exact read residuals for changing orthogonal protection.

The scalar read vector and target are fixed. The old protection subspace and
step size may change with time. Every step uses the corresponding exact
orthogonal-complement projection, with no optimizer state.
-/

noncomputable section

namespace KAM.ScheduledProjectedRead

open scoped BigOperators InnerProductSpace Topology
open Filter Submodule

def cumulativeStrength (α : ℕ → ℝ) (n : ℕ) : ℝ :=
  ∑ t ∈ Finset.range n, α t

/-- Nonnegative steps make cumulative strength nondecreasing. -/
theorem cumulative_strength_monotone (α : ℕ → ℝ) (nonnegative : ∀ t, 0 ≤ α t) :
    Monotone (cumulativeStrength α) := by
  apply monotone_nat_of_le_succ
  intro n
  simp only [cumulativeStrength, Finset.sum_range_succ]
  exact le_add_of_nonneg_right (nonnegative n)

/-- For a nonnegative schedule, unbounded finite accumulation is divergence. -/
theorem cumulative_strength_diverges_of_unbounded (α : ℕ → ℝ)
    (nonnegative : ∀ t, 0 ≤ α t) (unbounded : ∀ bound : ℝ, ∃ n, bound ≤ cumulativeStrength α n) :
    Tendsto (cumulativeStrength α) atTop atTop := by
  apply tendsto_atTop.2
  intro bound
  obtain ⟨n, ht⟩ := unbounded bound
  exact eventually_atTop.2 ⟨n, fun t hnt => ht.trans (cumulative_strength_monotone α nonnegative hnt)⟩

section Scalar

/-- A variable scalar recurrence has an exact finite product. -/
theorem exact_residual_product (r α : ℕ → ℝ)
    (law : ∀ t, r (t+1) = (1 - α t) * r t) (n : ℕ) :
    r n = r 0 * ∏ t ∈ Finset.range n, (1 - α t) := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [law, Finset.prod_range_succ, ih]
      ring

private theorem abs_residual_product (r α : ℕ → ℝ)
    (law : ∀ t, r (t+1) = (1 - α t) * r t)
    (atMostOne : ∀ t, α t ≤ 1) (n : ℕ) :
    |r n| = |r 0| * ∏ t ∈ Finset.range n, (1 - α t) := by
  rw [exact_residual_product r α law n, abs_mul]
  rw [abs_of_nonneg (Finset.prod_nonneg fun t _ => sub_nonneg.mpr (atMostOne t))]

/-- The finite residual envelope follows from (1-a le e^{-a}). -/
theorem finite_residual_exp_envelope (r α : ℕ → ℝ)
    (law : ∀ t, r (t+1) = (1 - α t) * r t)
    (atMostOne : ∀ t, α t ≤ 1) (n : ℕ) :
    |r n| ≤ |r 0| * Real.exp (-cumulativeStrength α n) := by
  have prodBound : (∏ t ∈ Finset.range n, (1-α t)) ≤
      ∏ t ∈ Finset.range n, Real.exp (-α t) := by
    apply Finset.prod_le_prod (fun t _ => sub_nonneg.mpr (atMostOne t))
    intro t _
    have h := Real.add_one_le_exp (-α t)
    linarith
  rw [← Real.exp_sum, Finset.sum_neg_distrib] at prodBound
  rw [abs_residual_product r α law atMostOne n]
  exact mul_le_mul_of_nonneg_left prodBound (abs_nonneg _)

/-- Divergence of cumulative strength makes the residual vanish. -/
theorem residual_converges_of_cumulative_divergence (r α : ℕ → ℝ)
    (law : ∀ t, r (t+1) = (1 - α t) * r t)
    (atMostOne : ∀ t, α t ≤ 1)
    (diverges : Tendsto (cumulativeStrength α) atTop atTop) :
    Tendsto r atTop (𝓝 0) := by
  have expLimit := Real.tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp diverges)
  have upper : Tendsto (fun n => |r 0| * Real.exp (-cumulativeStrength α n)) atTop (𝓝 0) := by
    simpa only [Function.comp_apply, mul_zero] using expLimit.const_mul |r 0|
  apply (tendsto_zero_iff_abs_tendsto_zero r).mpr
  exact squeeze_zero (fun n => abs_nonneg (r n)) (finite_residual_exp_envelope r α law atMostOne) upper

private theorem exp_lower_one_step (a q : ℝ) (nonnegative : 0 ≤ a)
    (atMost : a ≤ q) (belowOne : q < 1) :
    Real.exp (-(a / (1 - q))) ≤ 1 - a := by
  have positive : 0 < 1 - a := sub_pos.mpr (atMost.trans_lt belowOne)
  have rewriteInverse : 1 - (1-a)⁻¹ = -(a / (1-a)) := by
    field_simp [positive.ne']
    ring
  have logLower : -(a / (1-a)) ≤ Real.log (1-a) := by
    rw [← rewriteInverse]
    exact Real.one_sub_inv_le_log_of_pos positive
  have fraction : a / (1-a) ≤ a / (1-q) := by
    exact div_le_div_of_nonneg_left nonnegative (sub_pos.mpr belowOne) (sub_le_sub_left atMost 1)
  calc
    _ ≤ Real.exp (-(a / (1-a))) := Real.exp_le_exp.mpr (neg_le_neg fraction)
    _ ≤ Real.exp (Real.log (1-a)) := Real.exp_le_exp.mpr logLower
    _ = _ := Real.exp_log positive

/-- Uniform separation from strength one gives a quantitative lower envelope. -/
theorem finite_residual_exp_lower (r α : ℕ → ℝ) (q : ℝ)
    (law : ∀ t, r (t+1) = (1 - α t) * r t)
    (nonnegative : ∀ t, 0 ≤ α t) (atMost : ∀ t, α t ≤ q) (belowOne : q < 1) (n : ℕ) :
    |r 0| * Real.exp (-(cumulativeStrength α n / (1-q))) ≤ |r n| := by
  have prodBound : (∏ t ∈ Finset.range n, Real.exp (-(α t / (1-q)))) ≤
      ∏ t ∈ Finset.range n, (1-α t) := by
    apply Finset.prod_le_prod (fun _ _ => Real.exp_nonneg _)
    exact fun t _ => exp_lower_one_step _ _ (nonnegative t) (atMost t) belowOne
  have exponent :
      (∑ t ∈ Finset.range n, -(α t / (1-q))) = -(cumulativeStrength α n / (1-q)) := by
    simp only [cumulativeStrength, Finset.sum_neg_distrib, div_eq_mul_inv, Finset.sum_mul]
  rw [← Real.exp_sum, exponent] at prodBound
  rw [abs_residual_product r α law (fun t => (atMost t).trans belowOne.le) n]
  exact mul_le_mul_of_nonneg_left prodBound (abs_nonneg _)

/-- Finite cumulative strength and a uniform gap from one leave a positive
residual floor when the initial residual is nonzero. -/
theorem bounded_cumulative_obstructs_convergence (r α : ℕ → ℝ) (q budget : ℝ)
    (law : ∀ t, r (t+1) = (1 - α t) * r t)
    (nonnegative : ∀ t, 0 ≤ α t) (atMost : ∀ t, α t ≤ q) (belowOne : q < 1)
    (bounded : ∀ n, cumulativeStrength α n ≤ budget) (initialNonzero : r 0 ≠ 0) :
    (∀ n, |r 0| * Real.exp (-(budget / (1-q))) ≤ |r n|) ∧ ¬ Tendsto r atTop (𝓝 0) := by
  have floorAt (n : ℕ) : |r 0| * Real.exp (-(budget / (1-q))) ≤ |r n| := by
    refine (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (abs_nonneg _)).trans
      (finite_residual_exp_lower r α q law nonnegative atMost belowOne n)
    exact neg_le_neg (div_le_div_of_nonneg_right (bounded n) (sub_pos.mpr belowOne).le)
  refine ⟨floorAt, ?_⟩
  intro proposed
  have impossible : |r 0| * Real.exp (-(budget / (1-q))) ≤ 0 :=
    ge_of_tendsto' ((tendsto_zero_iff_abs_tendsto_zero r).mp proposed) floorAt
  exact (not_le_of_gt (mul_pos (abs_pos.mpr initialNonzero) (Real.exp_pos _))) impossible

end Scalar

section Projected

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

open KAM.FixedReadLeastSquares (residual)

def effectiveStrength (spans : ℕ → Submodule ℝ E) (projectable : ∀ t, (spans t).HasOrthogonalProjection)
    (newRead : E) (step : ℕ → ℝ) (t : ℕ) : ℝ :=
  letI := projectable t
  step t * ‖((spans t)ᗮ).starProjection newRead‖ ^ 2

def scheduledState (spans : ℕ → Submodule ℝ E) (projectable : ∀ t, (spans t).HasOrthogonalProjection)
    (newRead : E) (target : ℝ) (step : ℕ → ℝ) (start : E) : ℕ → E
  | 0 => start
  | t+1 =>
      letI := projectable t
      KAM.ProjectedReadDrift.projectedGradientStep (spans t) newRead target (step t)
        (scheduledState spans projectable newRead target step start t)

/-- The new residual contracts by the retained squared projection norm at each step. -/
theorem scheduled_projected_residual_step (spans : ℕ → Submodule ℝ E)
    (projectable : ∀ t, (spans t).HasOrthogonalProjection)
    (newRead : E) (target : ℝ) (step : ℕ → ℝ) (start : E) (t : ℕ) :
    residual newRead target (scheduledState spans projectable newRead target step start (t+1)) =
      (1 - effectiveStrength spans projectable newRead step t) *
        residual newRead target (scheduledState spans projectable newRead target step start t) := by
  letI := projectable t
  exact KAM.ProjectedReadDrift.projected_step_own_residual (spans t) newRead _ target (step t)

/-- The parameter path realizes the exact scalar finite product. -/
theorem scheduled_projected_residual_product (spans : ℕ → Submodule ℝ E)
    (projectable : ∀ t, (spans t).HasOrthogonalProjection)
    (newRead : E) (target : ℝ) (step : ℕ → ℝ) (start : E) (n : ℕ) :
    residual newRead target (scheduledState spans projectable newRead target step start n) =
      residual newRead target start *
        ∏ t ∈ Finset.range n, (1 - effectiveStrength spans projectable newRead step t) := by
  exact exact_residual_product (fun t => residual newRead target
    (scheduledState spans projectable newRead target step start t)) _
    (scheduled_projected_residual_step spans projectable newRead target step start) n

theorem scheduled_projected_exp_envelope (spans : ℕ → Submodule ℝ E)
    (projectable : ∀ t, (spans t).HasOrthogonalProjection)
    (newRead : E) (target : ℝ) (step : ℕ → ℝ) (start : E)
    (atMostOne : ∀ t, effectiveStrength spans projectable newRead step t ≤ 1) (n : ℕ) :
    |residual newRead target (scheduledState spans projectable newRead target step start n)| ≤
      |residual newRead target start| *
        Real.exp (-cumulativeStrength (effectiveStrength spans projectable newRead step) n) := by
  exact finite_residual_exp_envelope (fun t => residual newRead target
    (scheduledState spans projectable newRead target step start t)) _
    (scheduled_projected_residual_step spans projectable newRead target step start) atMostOne n

/-- Infinite accumulated retained strength suffices for a fixed projected read,
even if the protected old span changes on every step. -/
theorem scheduled_projected_converges (spans : ℕ → Submodule ℝ E)
    (projectable : ∀ t, (spans t).HasOrthogonalProjection)
    (newRead : E) (target : ℝ) (step : ℕ → ℝ) (start : E)
    (atMostOne : ∀ t, effectiveStrength spans projectable newRead step t ≤ 1)
    (diverges : Tendsto (cumulativeStrength (effectiveStrength spans projectable newRead step))
      atTop atTop) :
    Tendsto (fun t => residual newRead target
      (scheduledState spans projectable newRead target step start t)) atTop (𝓝 0) := by
  exact residual_converges_of_cumulative_divergence _ _
    (scheduled_projected_residual_step spans projectable newRead target step start) atMostOne diverges

/-- A projected path has a uniform positive residual floor under bounded
cumulative strength and a uniform gap from exact one-step correction. -/
theorem scheduled_projected_bounded_obstruction (spans : ℕ → Submodule ℝ E)
    (projectable : ∀ t, (spans t).HasOrthogonalProjection)
    (newRead : E) (target : ℝ) (step : ℕ → ℝ) (start : E) (q budget : ℝ)
    (nonnegative : ∀ t, 0 ≤ effectiveStrength spans projectable newRead step t)
    (atMost : ∀ t, effectiveStrength spans projectable newRead step t ≤ q) (belowOne : q < 1)
    (bounded : ∀ n, cumulativeStrength (effectiveStrength spans projectable newRead step) n ≤ budget)
    (initialNonzero : residual newRead target start ≠ 0) :
    (∀ n, |residual newRead target start| * Real.exp (-(budget / (1-q))) ≤
      |residual newRead target (scheduledState spans projectable newRead target step start n)|) ∧
    (¬ Tendsto (fun n => residual newRead target
      (scheduledState spans projectable newRead target step start n)) atTop (𝓝 0)) := by
  exact bounded_cumulative_obstructs_convergence (fun t => residual newRead target
    (scheduledState spans projectable newRead target step start t)) _ q budget
    (scheduled_projected_residual_step spans projectable newRead target step start)
    nonnegative atMost belowOne bounded initialNonzero

end Projected

end KAM.ScheduledProjectedRead
