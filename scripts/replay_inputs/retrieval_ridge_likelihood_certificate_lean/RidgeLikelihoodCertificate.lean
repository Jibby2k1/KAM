import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A strong-convex support certificate and finite affine-logit likelihood geometry. -/

namespace KAM.RidgeLikelihoodCertificate

open scoped BigOperators InnerProductSpace

/-- Completion of the scalar square at the proposed support. -/
theorem scalar_completed_square (g d : ℝ) {mu : ℝ} (positive : 0 < mu) :
    g * d - mu / 2 * d ^ 2 = g ^ 2 / (2 * mu) - (mu * d - g) ^ 2 / (2 * mu) := by
  field_simp [ne_of_gt positive]
  ring

section Certificate

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A lower support at one point gives a gap bound to every comparison point. -/
theorem gradient_gap_to_every_point (f : E → ℝ) (x y g : E) {mu : ℝ} (positive : 0 < mu)
    (support : f x + ⟪g, y - x⟫_ℝ + mu / 2 * ‖y - x‖ ^ 2 ≤ f y) :
    f x - f y ≤ ‖g‖ ^ 2 / (2 * mu) := by
  have lower : -(‖g‖ * ‖y - x‖) ≤ ⟪g, y - x⟫_ℝ :=
    (neg_le_neg (abs_real_inner_le_norm g (y - x))).trans (neg_abs_le _)
  calc
    f x - f y ≤ ‖g‖ * ‖y - x‖ - mu / 2 * ‖y - x‖ ^ 2 := by linarith
    _ = ‖g‖ ^ 2 / (2 * mu) - (mu * ‖y - x‖ - ‖g‖) ^ 2 / (2 * mu) :=
      scalar_completed_square _ _ positive
    _ ≤ ‖g‖ ^ 2 / (2 * mu) := sub_le_self _ (by positivity)

/-- A stationary lower support at the comparator gives the parameter-distance certificate. -/
theorem stationary_distance_bound (f : E → ℝ) (x y g : E) {mu : ℝ} (positive : 0 < mu)
    (atX : f x + ⟪g, y - x⟫_ℝ + mu / 2 * ‖y - x‖ ^ 2 ≤ f y)
    (atY : f y + mu / 2 * ‖x - y‖ ^ 2 ≤ f x) :
    ‖x - y‖ ≤ ‖g‖ / mu := by
  have cauchy : -(‖g‖ * ‖y - x‖) ≤ ⟪g, y - x⟫_ℝ :=
    (neg_le_neg (abs_real_inner_le_norm g (y - x))).trans (neg_abs_le _)
  have h : mu * ‖x - y‖ ^ 2 ≤ ‖g‖ * ‖x - y‖ := by
    rw [norm_sub_rev y x] at atX cauchy
    linarith
  apply (le_div_iff₀ positive).2
  by_contra! bad
  have distance_pos : 0 < ‖x - y‖ := by
    by_contra! nonpositive
    have zero : ‖x - y‖ = 0 := le_antisymm nonpositive (norm_nonneg _)
    rw [zero, zero_mul] at bad
    exact (not_lt_of_ge (norm_nonneg _)) bad
  have strict := mul_lt_mul_of_pos_right bad distance_pos
  nlinarith

/-- A squared-norm ridge term converts a convex lower tangent into a strong lower support. -/
theorem ridge_adds_strong_lower_support (loss : E → ℝ) (x y g : E) (mu : ℝ)
    (tangent : loss x + ⟪g, y - x⟫_ℝ ≤ loss y) :
    (loss x + mu / 2 * ‖x‖ ^ 2) + ⟪g + mu • x, y - x⟫_ℝ + mu / 2 * ‖y - x‖ ^ 2 ≤
      loss y + mu / 2 * ‖y‖ ^ 2 := by
  have add_eq : x + (y - x) = y := by abel
  have expansion := norm_add_sq_real x (y - x)
  rw [add_eq] at expansion
  have scaled := congrArg (fun z : ℝ => mu / 2 * z) expansion
  rw [inner_add_left, real_inner_smul_left]
  linarith

end Certificate

/-- A one-dimensional quadratic has exact support and attains both constants. -/
theorem quadratic_witness (x y : ℝ) {mu : ℝ} (positive : 0 < mu) :
    mu / 2 * y ^ 2 = mu / 2 * x ^ 2 + (mu * x) * (y - x) + mu / 2 * (y - x) ^ 2 ∧
    mu / 2 * x ^ 2 - mu / 2 * (0 : ℝ) ^ 2 = (mu * x) ^ 2 / (2 * mu) ∧
    |x - 0| = |mu * x| / mu := by
  constructor
  · ring
  constructor
  · field_simp [ne_of_gt positive]
    ring
  · rw [sub_zero, abs_mul, abs_of_pos positive]
    field_simp [ne_of_gt positive]

section FiniteLikelihood

variable {C : Type*} [Fintype C]

noncomputable def weightedMean (p x : C → ℝ) : ℝ := ∑ i, p i * x i

noncomputable def covariance (p x y : C → ℝ) : ℝ :=
  ∑ i, p i * (x i - weightedMean p x) * (y i - weightedMean p y)

/-- General bilinear centering, including variance on the diagonal. -/
theorem centered_covariance (p x y : C → ℝ) (normalized : ∑ i, p i = 1) :
    covariance p x y = (∑ i, p i * x i * y i) - weightedMean p x * weightedMean p y := by
  let u := weightedMean p x
  let v := weightedMean p y
  unfold covariance
  change (∑ i, p i * (x i - u) * (y i - v)) = _
  calc
    _ = ∑ i, (p i * x i * y i - v * (p i * x i) - u * (p i * y i) + p i * (u * v)) := by
      exact Finset.sum_congr rfl fun i _ => by ring
    _ = _ := by
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
        ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_mul, normalized, one_mul]
      change (∑ i, p i * x i * y i) - v * u - u * v + u * v = _
      change _ = (∑ i, p i * x i * y i) - u * v
      ring

/-- The covariance form is positive semidefinite at nonnegative weights. -/
theorem covariance_diagonal_nonnegative (p x : C → ℝ) (nonnegative : ∀ i, 0 ≤ p i) :
    0 ≤ covariance p x x := by
  unfold covariance
  refine Finset.sum_nonneg fun i _ => ?_
  rw [mul_assoc]
  exact mul_nonneg (nonnegative i) (mul_self_nonneg _)

noncomputable def moment (a b : C → ℝ) (k : ℕ) (t : ℝ) : ℝ :=
  ∑ i, Real.exp (a i + t * b i) * (b i) ^ k

noncomputable def probabilities (a b : C → ℝ) (t : ℝ) (i : C) : ℝ :=
  Real.exp (a i + t * b i) / moment a b 0 t

/-- The zero-order exponential partition is positive for any nonempty candidate list. -/
theorem partition_pos [Nonempty C] (a b : C → ℝ) (t : ℝ) : 0 < moment a b 0 t := by
  unfold moment
  simp only [pow_zero, mul_one]
  exact Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty

/-- The model weights are precisely normalized. -/
theorem probabilities_normalized [Nonempty C] (a b : C → ℝ) (t : ℝ) :
    ∑ i, probabilities a b t i = 1 := by
  unfold probabilities
  rw [← Finset.sum_div]
  have h : (∑ i, Real.exp (a i + t * b i)) = moment a b 0 t := by simp [moment]
  rw [h, div_self (ne_of_gt (partition_pos _ _ _))]

/-- Derivatives of the normalized partition are obtained by increasing the moment order. -/
theorem moment_derivative (a b : C → ℝ) (k : ℕ) (t : ℝ) :
    HasDerivAt (moment a b k) (moment a b (k + 1) t) t := by
  unfold moment
  apply HasDerivAt.fun_sum
  intro i _
  have affine : HasDerivAt (fun s : ℝ => a i + s * b i) (b i) t := by
    simpa only [one_mul] using ((hasDerivAt_id t).mul_const (b i)).const_add (a i)
  have expDeriv := (Real.hasDerivAt_exp (a i + t * b i)).comp t affine
  have summand := expDeriv.mul_const (b i ^ k)
  convert summand using 1
  rw [pow_succ]
  ring

private theorem weighted_moment_ratio (a b : C → ℝ) (k : ℕ) (t : ℝ) :
    (∑ i, probabilities a b t i * (b i)^k) = moment a b k t / moment a b 0 t := by
  unfold probabilities
  change (∑ i, Real.exp (a i + t * b i) / moment a b 0 t * b i ^ k) =
      (∑ i, Real.exp (a i + t * b i) * b i ^ k) / moment a b 0 t
  rw [Finset.sum_div]
  exact Finset.sum_congr rfl fun i _ => by ring

private theorem covariance_moment_ratio [Nonempty C] (a b : C → ℝ) (t : ℝ) :
    covariance (probabilities a b t) b b =
      (moment a b 2 t * moment a b 0 t - (moment a b 1 t)^2) / (moment a b 0 t)^2 := by
  rw [centered_covariance _ _ _ (probabilities_normalized a b t)]
  have second : (∑ i, probabilities a b t i * b i * b i) = moment a b 2 t / moment a b 0 t := by
    rw [← weighted_moment_ratio a b 2 t]
    exact Finset.sum_congr rfl fun i _ => by ring
  have first : weightedMean (probabilities a b t) b = moment a b 1 t / moment a b 0 t := by
    simpa [weightedMean] using weighted_moment_ratio a b 1 t
  rw [second, first]
  field_simp [ne_of_gt (partition_pos a b t)]

/-- The second directional derivative of log-sum-exp is exactly softmax covariance. -/
theorem log_partition_second_derivative [Nonempty C] (a b : C → ℝ) (t : ℝ) :
    HasDerivAt (deriv (fun s => Real.log (moment a b 0 s))) (covariance (probabilities a b t) b b) t := by
  have deriv_eq : deriv (fun s => Real.log (moment a b 0 s)) = fun s => moment a b 1 s / moment a b 0 s := by
    funext s
    exact ((moment_derivative a b 0 s).log (ne_of_gt (partition_pos a b s))).deriv
  rw [deriv_eq, covariance_moment_ratio]
  simpa [pow_two] using (moment_derivative a b 1 t).div (moment_derivative a b 0 t)
    (ne_of_gt (partition_pos a b t))

/-- Subtracting any fixed affine positive-logit summary leaves the exact covariance unchanged. -/
theorem mean_positive_loss_second_derivative [Nonempty C] (a b : C → ℝ) (u v t : ℝ) :
    HasDerivAt (deriv (fun s => Real.log (moment a b 0 s) - (u + s * v)))
      (covariance (probabilities a b t) b b) t := by
  have deriv_eq : deriv (fun s => Real.log (moment a b 0 s) - (u + s * v)) =
      fun s => deriv (fun r => Real.log (moment a b 0 r)) s - v := by
    funext s
    have affine : HasDerivAt (fun r : ℝ => u + r * v) v s := by
      simpa only [one_mul] using ((hasDerivAt_id s).mul_const v).const_add u
    have logDiff := (moment_derivative a b 0 s).log (ne_of_gt (partition_pos a b s))
    exact (logDiff.fun_sub affine).deriv.trans (by rw [logDiff.deriv])
  rw [deriv_eq]
  simpa using (log_partition_second_derivative a b t).sub_const v

/-- The mean-positive likelihood has nonnegative second derivative along every affine line. -/
theorem mean_positive_directional_curvature_nonnegative [Nonempty C] (a b : C → ℝ) (u v t : ℝ) :
    0 ≤ deriv (deriv (fun s => Real.log (moment a b 0 s) - (u + s * v))) t := by
  rw [(mean_positive_loss_second_derivative a b u v t).deriv]
  exact covariance_diagonal_nonnegative _ _ (fun i => div_nonneg (Real.exp_nonneg _) (partition_pos a b t).le)

/-- The mean-positive loss is convex on every affine logit line. -/
theorem mean_positive_convex_on_line [Nonempty C] (a b : C → ℝ) (u v : ℝ) :
    ConvexOn ℝ Set.univ (fun s => Real.log (moment a b 0 s) - (u + s * v)) := by
  apply convexOn_of_deriv2_nonneg' convex_univ
  · intro t _
    have affine : HasDerivAt (fun s : ℝ => u + s * v) v t := by
      simpa only [one_mul] using ((hasDerivAt_id t).mul_const v).const_add u
    have logDiff := (moment_derivative a b 0 t).log (ne_of_gt (partition_pos a b t))
    exact (logDiff.fun_sub affine).differentiableAt.differentiableWithinAt
  · intro t _
    exact (mean_positive_loss_second_derivative a b u v t).differentiableAt.differentiableWithinAt
  · intro t _
    exact mean_positive_directional_curvature_nonnegative a b u v t

/-- The explicit train-positive weights produce an affine summary of the same logits. -/
theorem weighted_positive_summary_affine (p a b : C → ℝ) (t : ℝ) :
    weightedMean p (fun i => a i + t * b i) = weightedMean p a + t * weightedMean p b := by
  unfold weightedMean
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The convex affine-line loss has a lower tangent from zero to the unit comparator. -/
theorem mean_positive_line_tangent [Nonempty C] (a b : C → ℝ) (u v : ℝ) :
    Real.log (moment a b 0 0) - u + (moment a b 1 0 / moment a b 0 0 - v) ≤
      Real.log (moment a b 0 1) - (u + v) := by
  have affine : HasDerivAt (fun s : ℝ => u + s * v) v 0 := by
    simpa only [one_mul] using ((hasDerivAt_id (0 : ℝ)).mul_const v).const_add u
  have logDiff := (moment_derivative a b 0 0).log (ne_of_gt (partition_pos a b 0))
  have h := (mean_positive_convex_on_line a b u v).le_slope_of_hasDerivAt
    (Set.mem_univ (0 : ℝ)) (Set.mem_univ (1 : ℝ)) zero_lt_one (logDiff.fun_sub affine)
  simp only [slope_def_field, sub_zero, div_one, one_mul, zero_mul, add_zero, Nat.zero_add] at h
  linarith

end FiniteLikelihood
end KAM.RidgeLikelihoodCertificate
