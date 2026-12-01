import FixedReadLeastSquares
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic.Abel

/-!
Fixed scalar expert reads under scheduled plain gradient descent.

Each read has one coefficient vector, target and step size, fixed for the
entire schedule. Pairwise orthogonality is a statement about the coefficient
vectors in every state. Disjoint expert supports are one way to obtain it.
-/

noncomputable section

namespace KAM.OrthogonalFixedReads

open scoped BigOperators InnerProductSpace Topology
open Filter
open KAM.FixedReadLeastSquares

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Updating read `a` changes read `b` exactly by the inner-product coupling. -/
theorem cross_residual_after_step (a b : E) (y z η : ℝ) (w : E) :
    residual b z (gradientStep a y η w) =
      residual b z w - (η * residual a y w) * ⟪b, a⟫_ℝ := by
  simp only [FixedReadLeastSquares.residual, gradientStep, inner_sub_right, real_inner_smul_right]
  ring

/-- Orthogonality eliminates the cross effect for every target, step and state. -/
theorem orthogonal_residual_unchanged (a b : E) (y z η : ℝ) (w : E)
    (orthogonal : ⟪b, a⟫_ℝ = 0) :
    residual b z (gradientStep a y η w) = residual b z w := by
  rw [cross_residual_after_step, orthogonal, mul_zero, sub_zero]

/-- A nonzero active displacement factor makes zero cross effect equivalent
to orthogonality. -/
theorem residual_unchanged_iff_orthogonal (a b : E) (y z η : ℝ) (w : E)
    (active : η * residual a y w ≠ 0) :
    residual b z (gradientStep a y η w) = residual b z w ↔ ⟪b, a⟫_ℝ = 0 := by
  rw [cross_residual_after_step, sub_eq_self]
  exact ⟨fun h => (mul_eq_zero.mp h).resolve_left active, fun h => by rw [h, mul_zero]⟩

/-- The two full parameter updates commute at arbitrary fixed step sizes. -/
theorem orthogonal_gradient_steps_commute (a b : E) (y z η θ : ℝ)
    (orthogonal : ⟪a, b⟫_ℝ = 0) :
    Function.Commute (gradientStep a y η) (gradientStep b z θ) := by
  intro w
  have reverse : ⟪b, a⟫_ℝ = 0 := (real_inner_comm _ _).trans orthogonal
  change gradientStep b z θ w - (η * residual a y (gradientStep b z θ w)) • a =
    gradientStep a y η w - (θ * residual b z (gradientStep a y η w)) • b
  rw [orthogonal_residual_unchanged _ _ _ _ _ _ orthogonal,
    orthogonal_residual_unchanged _ _ _ _ _ _ reverse]
  unfold gradientStep
  abel

/-- Disjoint coordinate supports produce zero interference for Euclidean reads. -/
theorem disjoint_coordinates_orthogonal {J : Type*} [Fintype J] (a b : EuclideanSpace ℝ J)
    (disjoint : ∀ j, a j = 0 ∨ b j = 0) :
    ⟪a, b⟫_ℝ = 0 := by
  rw [PiLp.inner_apply]
  apply Finset.sum_eq_zero
  intro j _
  rcases disjoint j with ha | hb
  · rw [ha, inner_zero_left]
  · rw [hb, inner_zero_right]

section Schedule

variable {I : Type*}

def scheduledPath (a : I → E) (y η : I → ℝ) (schedule : ℕ → I) (start : E) : ℕ → E
  | 0 => start
  | n + 1 => gradientStep (a (schedule n)) (y (schedule n)) (η (schedule n))
      (scheduledPath a y η schedule start n)

variable [DecidableEq I]

def exposureCount (schedule : ℕ → I) (i : I) : ℕ → ℕ
  | 0 => 0
  | n + 1 => exposureCount schedule i n + if schedule n = i then 1 else 0

/-- A possibly adaptive realized index stream determines each residual
through the number of times its own read was updated. -/
theorem scheduled_residual_by_count (a : I → E) (y η : I → ℝ) (schedule : ℕ → I) (start : E)
    (orthogonal : Pairwise fun i j => ⟪a i, a j⟫_ℝ = 0) (i : I) (n : ℕ) :
    residual (a i) (y i) (scheduledPath a y η schedule start n) =
      (shrink (a i) (η i)) ^ (exposureCount schedule i n) * residual (a i) (y i) start := by
  induction n with
  | zero => simp [scheduledPath, exposureCount]
  | succ n ih =>
      by_cases hi : schedule n = i
      · rw [scheduledPath, exposureCount, hi, if_pos rfl, residual_after_step, ih, pow_succ]
        ring
      · rw [scheduledPath, exposureCount, if_neg hi, add_zero,
            orthogonal_residual_unchanged _ _ _ _ _ _ (orthogonal (Ne.symm hi))]
        exact ih

/-- Matching exposure counts imply exactly matching residuals for the read. -/
theorem scheduled_residual_order_independent (a : I → E) (y η : I → ℝ)
    (first second : ℕ → I) (start : E) (orthogonal : Pairwise fun i j => ⟪a i, a j⟫_ℝ = 0)
    (i : I) (m n : ℕ) (counts : exposureCount first i m = exposureCount second i n) :
    residual (a i) (y i) (scheduledPath a y η first start m) =
      residual (a i) (y i) (scheduledPath a y η second start n) := by
  rw [scheduled_residual_by_count a y η first start orthogonal,
      scheduled_residual_by_count a y η second start orthogonal, counts]

/-- The count never decreases, regardless of the next selected read. -/
theorem exposure_count_monotone (schedule : ℕ → I) (i : I) :
    Monotone (exposureCount schedule i) := by
  apply monotone_nat_of_le_succ
  intro n
  rw [exposureCount]
  exact Nat.le_add_right _ _

/-- Unbounded integer exposure counts tend to infinity. -/
theorem unbounded_exposure_tends_to_infinity (schedule : ℕ → I) (i : I)
    (unbounded : ∀ k, ∃ n, k ≤ exposureCount schedule i n) :
    Tendsto (exposureCount schedule i) atTop atTop := by
  apply tendsto_atTop.2
  intro k
  rcases unbounded k with ⟨n, hn⟩
  exact eventually_atTop.2 ⟨n, fun t ht => hn.trans (exposure_count_monotone schedule i ht)⟩

/-- For one indefinitely exposed read in the strictly stable step interval,
its residual converges to zero without any fairness condition on other reads. -/
theorem scheduled_residual_tends_to_zero (a : I → E) (y η : I → ℝ) (schedule : ℕ → I) (start : E)
    (orthogonal : Pairwise fun i j => ⟪a i, a j⟫_ℝ = 0) (i : I)
    (unbounded : ∀ k, ∃ n, k ≤ exposureCount schedule i n)
    (lower : 0 < η i * ‖a i‖ ^ 2) (upper : η i * ‖a i‖ ^ 2 < 2) :
    Tendsto (fun n => residual (a i) (y i) (scheduledPath a y η schedule start n)) atTop (𝓝 0) := by
  have pathLimit := (residual_tends_to_zero (a i) (y i) (η i) start lower upper).comp
    (unbounded_exposure_tends_to_infinity schedule i unbounded)
  convert pathLimit using 1
  funext n
  rw [scheduled_residual_by_count a y η schedule start orthogonal, Function.comp_apply, residual_geometric]

section FiniteSchedule

variable [Fintype I]

/-- The displacement contributed by one read equals its own repeated
single-read path displacement at the observed count. -/
def readDisplacement (a : E) (y η : ℝ) (start : E) (n : ℕ) : E :=
  fixedPath a y η start n - start

private theorem read_displacement_succ (a : E) (y η : ℝ) (start : E) (n : ℕ) :
    readDisplacement a y η start (n + 1) =
      readDisplacement a y η start n -
        (η * ((shrink a η)^n * residual a y start)) • a := by
  change (fixedPath a y η start n -
    (η * residual a y (fixedPath a y η start n)) • a) - start = _
  rw [residual_geometric]
  unfold readDisplacement
  abel

/-- The whole parameter state decomposes into a sum of independent
single-read displacements, without nonzero-norm or stability assumptions. -/
theorem scheduled_path_sum (a : I → E) (y η : I → ℝ) (schedule : ℕ → I) (start : E)
    (orthogonal : Pairwise fun i j => ⟪a i, a j⟫_ℝ = 0) (n : ℕ) :
    scheduledPath a y η schedule start n =
      start + ∑ i, readDisplacement (a i) (y i) (η i) start (exposureCount schedule i n) := by
  induction n with
  | zero => simp [scheduledPath, exposureCount, readDisplacement, fixedPath, path]
  | succ n ih =>
      let j := schedule n
      let displacement (i : I) (t : ℕ) :=
        readDisplacement (a i) (y i) (η i) start (exposureCount schedule i t)
      let delta := (η j * ((shrink (a j) (η j)) ^ (exposureCount schedule j n) *
        residual (a j) (y j) start)) • a j
      have localDelta (i : I) :
          displacement i (n + 1) = displacement i n - (if i = j then delta else 0) := by
        dsimp only [displacement]
        by_cases hi : i = j
        · subst i
          rw [if_pos rfl, exposureCount]
          have same : schedule n = j := rfl
          rw [if_pos same]
          exact read_displacement_succ (a j) (y j) (η j) start _
        · have notSelected : schedule n ≠ i := Ne.symm hi
          rw [if_neg hi, sub_zero, exposureCount, if_neg notSelected, add_zero]
      change gradientStep (a j) (y j) (η j) (scheduledPath a y η schedule start n) =
        start + ∑ i, displacement i (n + 1)
      unfold gradientStep
      rw [scheduled_residual_by_count a y η schedule start orthogonal j n, ih]
      change start + (∑ i, displacement i n) - delta = _
      simp_rw [localDelta]
      rw [Finset.sum_sub_distrib, Finset.sum_ite_eq', if_pos (Finset.mem_univ j)]
      abel

/-- Matching counts for every read determine the same full final parameter state. -/
theorem scheduled_path_order_independent (a : I → E) (y η : I → ℝ)
    (first second : ℕ → I) (start : E) (orthogonal : Pairwise fun i j => ⟪a i, a j⟫_ℝ = 0)
    (m n : ℕ) (counts : ∀ i, exposureCount first i m = exposureCount second i n) :
    scheduledPath a y η first start m = scheduledPath a y η second start n := by
  rw [scheduled_path_sum a y η first start orthogonal,
      scheduled_path_sum a y η second start orthogonal]
  simp_rw [counts]

/-- The limit reached if every fixed read has a stable step and is
exposed without bound. -/
def jointLimit (a : I → E) (y : I → ℝ) (start : E) : E :=
  start - ∑ i, (residual (a i) (y i) start / ‖a i‖ ^ 2) • a i

/-- The full finite-family parameter state converges to the explicit joint solution. -/
theorem scheduled_path_tends_to_joint_limit (a : I → E) (y η : I → ℝ) (schedule : ℕ → I) (start : E)
    (orthogonal : Pairwise fun i j => ⟪a i, a j⟫_ℝ = 0)
    (unbounded : ∀ i k, ∃ n, k ≤ exposureCount schedule i n)
    (lower : ∀ i, 0 < η i * ‖a i‖ ^ 2) (upper : ∀ i, η i * ‖a i‖ ^ 2 < 2) :
    Tendsto (scheduledPath a y η schedule start) atTop (𝓝 (jointLimit a y start)) := by
  have displacement_limit (i : I) :
      Tendsto (fun n => readDisplacement (a i) (y i) (η i) start (exposureCount schedule i n))
        atTop (𝓝 (-((residual (a i) (y i) start / ‖a i‖ ^ 2) • a i))) := by
    have nonzero : ‖a i‖ ^ 2 ≠ 0 := by
      intro zero
      simpa [zero] using lower i
    have sh : |shrink (a i) (η i)| < 1 := by
      unfold shrink
      exact abs_lt.mpr ⟨by linarith [upper i], by linarith [lower i]⟩
    have power := (tendsto_pow_atTop_nhds_zero_of_abs_lt_one sh).comp
      (unbounded_exposure_tends_to_infinity schedule i (unbounded i))
    have coeff : Tendsto (fun n => lineCoefficient (a i) (η i) (exposureCount schedule i n))
        atTop (𝓝 (1 / ‖a i‖ ^ 2)) := by
      simpa only [lineCoefficient, Function.comp_apply, sub_zero] using
        (tendsto_const_nhds.sub power).div_const (‖a i‖ ^ 2)
    have state := ((coeff.mul_const (residual (a i) (y i) start)).smul_const (a i)).neg
    have closedForm (n : ℕ) :
        readDisplacement (a i) (y i) (η i) start (exposureCount schedule i n) =
          -((lineCoefficient (a i) (η i) (exposureCount schedule i n) * residual (a i) (y i) start) • a i) := by
      unfold readDisplacement
      rw [exact_path _ _ _ _ _ nonzero]
      abel
    simp_rw [closedForm]
    simpa only [one_div, inv_mul_eq_div] using state
  have initial : Tendsto (fun _ : ℕ => start) atTop (𝓝 start) := tendsto_const_nhds
  have hsum := initial.add (tendsto_finset_sum (Finset.univ : Finset I)
    fun i _ => displacement_limit i)
  have states (n : ℕ) := scheduled_path_sum a y η schedule start orthogonal n
  change Tendsto (fun n => scheduledPath a y η schedule start n) atTop _
  simp_rw [states]
  simpa only [jointLimit, Finset.sum_neg_distrib, sub_eq_add_neg] using hsum

/-- The limiting state satisfies each of the read targets simultaneously. -/
theorem joint_limit_satisfies_reads (a : I → E) (y η : I → ℝ) (schedule : ℕ → I) (start : E)
    (orthogonal : Pairwise fun i j => ⟪a i, a j⟫_ℝ = 0)
    (unbounded : ∀ i k, ∃ n, k ≤ exposureCount schedule i n)
    (lower : ∀ i, 0 < η i * ‖a i‖ ^ 2) (upper : ∀ i, η i * ‖a i‖ ^ 2 < 2) (i : I) :
    residual (a i) (y i) (jointLimit a y start) = 0 := by
  have cont : Continuous (FixedReadLeastSquares.residual (a i) (y i)) :=
    (innerSL ℝ (a i)).continuous.sub continuous_const
  have readLimit := (cont.tendsto _).comp
    (scheduled_path_tends_to_joint_limit a y η schedule start orthogonal unbounded lower upper)
  exact tendsto_nhds_unique readLimit
    (scheduled_residual_tends_to_zero a y η schedule start orthogonal i (unbounded i) (lower i) (upper i))

end FiniteSchedule

end Schedule

section Projection

/-- Remove the component of the new read along the old read. -/
def orthogonalized (a b : E) : E :=
  b - (⟪a, b⟫_ℝ / ‖a‖ ^ 2) • a

theorem orthogonalized_old_inner_zero (a b : E) (oldNonzero : ‖a‖ ^ 2 ≠ 0) :
    ⟪a, orthogonalized a b⟫_ℝ = 0 := by
  simp only [orthogonalized, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
  rw [div_mul_cancel₀ _ oldNonzero, sub_self]

theorem orthogonalized_new_inner (a b : E) :
    ⟪b, orthogonalized a b⟫_ℝ = ‖b‖ ^ 2 - ⟪a, b⟫_ℝ ^ 2 / ‖a‖ ^ 2 := by
  simp only [orthogonalized, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
  rw [real_inner_comm a b, div_mul_eq_mul_div]
  ring

/-- The new read's effective curvature is the squared length of its
projected direction. -/
theorem orthogonalized_norm_sq (a b : E) (oldNonzero : ‖a‖ ^ 2 ≠ 0) :
    ‖orthogonalized a b‖ ^ 2 = ‖b‖ ^ 2 - ⟪a, b⟫_ℝ ^ 2 / ‖a‖ ^ 2 := by
  calc
    ‖orthogonalized a b‖ ^ 2 = ⟪orthogonalized a b, orthogonalized a b⟫_ℝ :=
      (real_inner_self_eq_norm_sq _).symm
    _ = ⟪b - (⟪a, b⟫_ℝ / ‖a‖ ^ 2) • a, orthogonalized a b⟫_ℝ := rfl
    _ = ⟪b, orthogonalized a b⟫_ℝ := by
      rw [inner_sub_left, real_inner_smul_left, orthogonalized_old_inner_zero a b oldNonzero,
        mul_zero, sub_zero]
    _ = _ := orthogonalized_new_inner a b

/-- Use the new read residual but remove the old direction from its update. -/
def protectedGradientStep (a b : E) (z η : ℝ) (w : E) : E :=
  w - (η * residual b z w) • orthogonalized a b

/-- This projected step preserves the old scalar output and has the stated
exact multiplicative residual factor for the new read. -/
theorem projected_step_residuals (a b : E) (y z η : ℝ) (w : E) (oldNonzero : ‖a‖ ^ 2 ≠ 0) :
    residual a y (protectedGradientStep a b z η w) = residual a y w ∧
    residual b z (protectedGradientStep a b z η w) =
      (1 - η * (‖b‖ ^ 2 - ⟪a, b⟫_ℝ ^ 2 / ‖a‖ ^ 2)) * residual b z w := by
  constructor
  · simp only [FixedReadLeastSquares.residual, protectedGradientStep, inner_sub_right,
      real_inner_smul_right, orthogonalized_old_inner_zero a b oldNonzero, mul_zero, sub_zero]
  · simp only [FixedReadLeastSquares.residual, protectedGradientStep, inner_sub_right,
      real_inner_smul_right, orthogonalized_new_inner]
    ring

end Projection

end KAM.OrthogonalFixedReads
