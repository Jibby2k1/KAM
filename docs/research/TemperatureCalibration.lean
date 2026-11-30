import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
The free scalar is inverse temperature; the classifier logits and target
are frozen. The negative log probability is a log partition minus the
scaled target score. Neither the data nor the label changes with the scalar.
-/

namespace KAM.TemperatureCalibration

open scoped BigOperators

variable {I : Type*}

noncomputable def moment (labels : Finset I) (scores : I → ℝ) (order : ℕ) (t : ℝ) : ℝ :=
  ∑ i ∈ labels, scores i ^ order * Real.exp (t * scores i)

noncomputable def meanScore (labels : Finset I) (scores : I → ℝ) (t : ℝ) : ℝ :=
  moment labels scores 1 t / moment labels scores 0 t

noncomputable def nll (labels : Finset I) (scores : I → ℝ) (target : I) (t : ℝ) : ℝ :=
  Real.log (moment labels scores 0 t) - t * scores target

/-- Positive inverse temperature preserves score order and ties. -/
theorem positive_scale_preserves_order (a b t : ℝ) (positive : 0 < t) :
    (t*a < t*b ↔ a < b) ∧ (t*a = t*b ↔ a = b) := by
  exact ⟨⟨fun h => lt_of_mul_lt_mul_left h positive.le, fun h => mul_lt_mul_of_pos_left h positive⟩,
    mul_right_inj' positive.ne'⟩

theorem partition_pos (labels : Finset I) (scores : I → ℝ) (t : ℝ)
    (nonempty : labels.Nonempty) : 0 < moment labels scores 0 t := by
  exact Finset.sum_pos (fun i _ => by simp [Real.exp_pos]) nonempty

theorem moment_hasDerivAt (labels : Finset I) (scores : I → ℝ) (order : ℕ) (t : ℝ) :
    HasDerivAt (moment labels scores order) (moment labels scores (order+1) t) t := by
  apply HasDerivAt.fun_sum
  intro i _
  convert (((hasDerivAt_id t).mul_const (scores i)).exp.const_mul (scores i ^ order)) using 1
  simp only [pow_succ, id_eq, one_mul]
  ring

/-- The NLL derivative is the normalized mean score minus the target score. -/
theorem nll_hasDerivAt (labels : Finset I) (scores : I → ℝ) (target : I) (t : ℝ)
    (nonempty : labels.Nonempty) :
    HasDerivAt (nll labels scores target) (meanScore labels scores t - scores target) t := by
  have hp := partition_pos labels scores t nonempty
  simpa [nll, meanScore, div_eq_mul_inv, mul_comm] using
    (((moment_hasDerivAt labels scores 0 t).log hp.ne').sub
      ((hasDerivAt_id t).mul_const (scores target)))

/-- Differentiating the mean gives the normalized second moment minus the squared mean. -/
theorem mean_hasDerivAt (labels : Finset I) (scores : I → ℝ) (t : ℝ)
    (nonempty : labels.Nonempty) :
    HasDerivAt (meanScore labels scores)
      (moment labels scores 2 t / moment labels scores 0 t - (meanScore labels scores t)^2) t := by
  have hp := partition_pos labels scores t nonempty
  convert (moment_hasDerivAt labels scores 1 t).div (moment_hasDerivAt labels scores 0 t) hp.ne' using 1
  simp only [meanScore, Nat.reduceAdd]
  field_simp

/-- The second moment gap equals the normalized weighted square deviations. -/
theorem centered_variance (labels : Finset I) (scores : I → ℝ) (t : ℝ)
    (nonempty : labels.Nonempty) :
    moment labels scores 2 t / moment labels scores 0 t - (meanScore labels scores t)^2 =
      (∑ i ∈ labels, (scores i - meanScore labels scores t)^2 * Real.exp (t * scores i)) /
        moment labels scores 0 t := by
  set m := meanScore labels scores t
  have expand :
      (∑ i ∈ labels, (scores i - m)^2 * Real.exp (t * scores i)) =
        moment labels scores 2 t - (2*m) * moment labels scores 1 t + m^2 * moment labels scores 0 t := by
    unfold moment
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    simp only [pow_one, pow_zero, one_mul]
    ring
  rw [expand]
  have hp := partition_pos labels scores t nonempty
  unfold m meanScore
  field_simp
  ring

theorem variance_nonneg (labels : Finset I) (scores : I → ℝ) (t : ℝ)
    (nonempty : labels.Nonempty) :
    0 ≤ moment labels scores 2 t / moment labels scores 0 t - (meanScore labels scores t)^2 := by
  rw [centered_variance labels scores t nonempty]
  exact div_nonneg
    (Finset.sum_nonneg (fun i _ => mul_nonneg (sq_nonneg _) (Real.exp_pos _).le))
    (partition_pos labels scores t nonempty).le

theorem nll_derivative_hasDerivAt (labels : Finset I) (scores : I → ℝ) (target : I)
    (t : ℝ) (nonempty : labels.Nonempty) :
    HasDerivAt (deriv (nll labels scores target))
      (moment labels scores 2 t / moment labels scores 0 t - (meanScore labels scores t)^2) t := by
  have first : deriv (nll labels scores target) = fun u => meanScore labels scores u - scores target :=
    funext fun u => (nll_hasDerivAt labels scores target u nonempty).deriv
  rw [first]
  exact (mean_hasDerivAt labels scores t nonempty).sub_const (scores target)

theorem nll_convex (labels : Finset I) (scores : I → ℝ) (target : I)
    (nonempty : labels.Nonempty) : ConvexOn ℝ Set.univ (nll labels scores target) := by
  apply convexOn_univ_of_deriv2_nonneg
  · exact fun t => (nll_hasDerivAt labels scores target t nonempty).differentiableAt
  · exact fun t => (nll_derivative_hasDerivAt labels scores target t nonempty).differentiableAt
  · intro t
    change 0 ≤ deriv (deriv (nll labels scores target)) t
    rw [(nll_derivative_hasDerivAt labels scores target t nonempty).deriv]
    exact variance_nonneg labels scores t nonempty


/-- Subtraction changes a pairwise decision exactly at its contrast threshold. -/
theorem contrast_order_iff (fa fb ha hb scale weight : ℝ) (positive : 0 < scale) :
    scale * (fb - weight * hb) < scale * (fa - weight * ha) ↔
      weight * (ha - hb) < fa - fb := by
  rw [mul_lt_mul_left positive]
  constructor <;> intro h <;> nlinarith

/-- Unit subtraction recovers a true pairwise context margin under additive nuisance. -/
theorem unit_contrast_cancels_additive_nuisance (signalA signalB nuisanceA nuisanceB offset : ℝ) :
    ((signalA + nuisanceA + offset) - nuisanceA) -
      ((signalB + nuisanceB + offset) - nuisanceB) = signalA - signalB := by
  ring

/-- Approximate nuisance scores retain the signal winner when their maximum
pairwise error is smaller than the true margin. -/
theorem unit_contrast_keeps_margin (signalA signalB nuisanceA nuisanceB offset errorA errorB bound : ℝ)
    (a : |errorA| ≤ bound) (b : |errorB| ≤ bound)
    (margin : 2 * bound < signalA - signalB) :
    (signalB + nuisanceB + offset) - (nuisanceB + errorB) <
      (signalA + nuisanceA + offset) - (nuisanceA + errorA) := by
  have upper := (abs_le.mp a).2
  have lower := (abs_le.mp b).1
  linarith


noncomputable def valueMoment (labels : Finset I) (scores values : I → ℝ)
    (order : ℕ) (temperature : ℝ) : ℝ :=
  ∑ i ∈ labels, values i * scores i ^ order * Real.exp (temperature * scores i)

noncomputable def valueMean (labels : Finset I) (scores values : I → ℝ) (temperature : ℝ) : ℝ :=
  valueMoment labels scores values 0 temperature / moment labels scores 0 temperature

theorem value_moment_hasDerivAt (labels : Finset I) (scores values : I → ℝ) (order : ℕ) (t : ℝ) :
    HasDerivAt (valueMoment labels scores values order)
      (valueMoment labels scores values (order+1) t) t := by
  apply HasDerivAt.fun_sum
  intro i _
  convert (((hasDerivAt_id t).mul_const (scores i)).exp.const_mul
    (values i * scores i ^ order)) using 1
  simp only [pow_succ, id_eq, one_mul]
  ring

/-- The derivative of a scalar value read is its softmax covariance with the scores. -/
theorem value_mean_covariance_derivative (labels : Finset I) (scores values : I → ℝ) (t : ℝ)
    (nonempty : labels.Nonempty) :
    HasDerivAt (valueMean labels scores values)
      (valueMoment labels scores values 1 t / moment labels scores 0 t -
       valueMean labels scores values t * meanScore labels scores t) t := by
  have positive := partition_pos labels scores t nonempty
  convert (value_moment_hasDerivAt labels scores values 0 t).div
    (moment_hasDerivAt labels scores 0 t) positive.ne' using 1
  simp only [valueMean, meanScore, Nat.zero_add]
  field_simp

/-- With two slots, the covariance is the product of score and value differences
times the product of the two normalized weights. -/
theorem two_slot_covariance (a b s t u v : ℝ) (weights : a+b=1) :
    a*s*u + b*t*v - (a*s+b*t)*(a*u+b*v) = a*b*(s-t)*(u-v) := by
  rw [show b=1-a by linarith]
  ring

end KAM.TemperatureCalibration
