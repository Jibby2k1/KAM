import LogitOscillation
import Mathlib.Analysis.Normed.Group.Basic

namespace KAM.ScoreCubeThreshold

variable {I A : Type*} [Fintype I] [Fintype A]

theorem exponential_threshold_branch_formula (anchor payoff : I → ℝ) (budget target : ℝ) :
    cubeSupport (Real.exp budget) (thresholdCoefficient (logitMass anchor) payoff target) =
      ∑ i, if target < payoff i then
             Real.exp (anchor i+budget)*(payoff i-target)
           else Real.exp (anchor i)*(payoff i-target) := by
  rw [signed_cube_positive_negative_formula]
  apply Finset.sum_congr rfl
  intro i _
  by_cases good : target < payoff i
  · have coef : 0 < thresholdCoefficient (logitMass anchor) payoff target i :=
      mul_pos (Real.exp_pos _) (sub_pos.mpr good)
    rw [if_pos coef,if_pos good]
    simp only [thresholdCoefficient,logitMass,Real.exp_add]
    ring
  · have coef : ¬ 0 < thresholdCoefficient (logitMass anchor) payoff target i :=
      not_lt_of_ge (mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le
        (sub_nonpos.mpr (le_of_not_gt good)))
    rw [if_neg coef,if_neg good]
    rfl

noncomputable def witness (a v : A → ℝ) : ℝ := ∑ j, a j*v j

omit [Fintype I] in
theorem coordinate_write_tolerance_implies_witness_threshold (a target prediction : A → ℝ) (ε : ℝ)
    (within : ∀ j, |prediction j-target j| ≤ ε) :
    witness a target-(∑ j, |a j|)*ε ≤ witness a prediction := by
  have upper :
      (∑ j, a j*(target j-prediction j)) ≤ (∑ j,|a j|)*ε := by
    rw [Finset.sum_mul]
    apply Finset.sum_le_sum
    intro j _
    calc
      _ ≤ |a j*(target j-prediction j)| := le_abs_self _
      _ = |a j| * |prediction j-target j| := by rw [abs_mul,abs_sub_comm (target j)]
      _ ≤ _ := mul_le_mul_of_nonneg_left (within j) (abs_nonneg _)
  unfold witness
  simp only [mul_sub,Finset.sum_sub_distrib] at upper
  linarith only [upper]

theorem witness_commutes_with_softmax_write (scores : I → ℝ) (values : I → A → ℝ) (a : A → ℝ) :
    witness a (fun j => softmaxWrite scores (fun i => values i j)) =
      softmaxWrite scores (fun i => witness a (values i)) := by
  let w := logitMass scores
  have exchange :
      (∑ j, a j*(∑ i, w i*values i j)) = ∑ i, w i*(∑ j, a j*values i j) := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring
  unfold witness softmaxWrite factorWrite
  simp only [one_mul,← mul_div_assoc,← Finset.sum_div]
  rw [exchange]

/-- The scalar certificate excludes every full write within the registered coordinate tolerance. -/
theorem softmax_oscillation_excludes_coordinate_match [Nonempty I]
    (anchor perturbation : I → ℝ) (values : I → A → ℝ) (a target : A → ℝ) (budget ε : ℝ)
    (oscillation : ∀ i j, perturbation i-perturbation j ≤ budget)
    (certificate : cubeSupport (Real.exp budget) (thresholdCoefficient (logitMass anchor)
      (fun i => witness a (values i)) (witness a target-(∑ j, |a j|)*ε)) < 0) :
    ¬ ∀ j, |softmaxWrite (fun i => anchor i+perturbation i) (fun i => values i j)-target j| ≤ ε := by
  intro possible
  have lower := coordinate_write_tolerance_implies_witness_threshold a target
    (fun j => softmaxWrite (fun i => anchor i+perturbation i) (fun i => values i j)) ε possible
  rw [witness_commutes_with_softmax_write] at lower
  have upper := softmax_oscillation_strict_exclusion anchor perturbation (fun i => witness a (values i))
    budget (witness a target-(∑ j, |a j|)*ε) oscillation certificate
  exact (not_lt_of_ge lower) upper

end KAM.ScoreCubeThreshold
