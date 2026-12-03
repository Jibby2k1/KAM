import FiniteCube
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace KAM.ScoreCubeThreshold

variable {I : Type*} [Fintype I]

noncomputable def logitMass (s : I → ℝ) (i : I) : ℝ := Real.exp (s i)

noncomputable def softmaxWrite (s payoff : I → ℝ) : ℝ :=
  factorWrite (logitMass s) (fun _ => 1) payoff

noncomputable def relativeFactor (d : I → ℝ) (shift : ℝ) (i : I) : ℝ :=
  Real.exp (d i-shift)

/-- An arbitrary common score shift cancels after normalization. -/
theorem softmax_relative_factor_identity (anchor perturbation payoff : I → ℝ) (shift : ℝ) :
    softmaxWrite (fun i => anchor i+perturbation i) payoff =
      factorWrite (logitMass anchor) (relativeFactor perturbation shift) payoff := by
  have point (i : I) : Real.exp (anchor i+perturbation i) =
      Real.exp shift*(relativeFactor perturbation shift i*logitMass anchor i) := by
    rw [show anchor i+perturbation i = shift+((perturbation i-shift)+anchor i) by ring,
      Real.exp_add,Real.exp_add]
    rfl
  have numerator : (∑ i, Real.exp (anchor i+perturbation i)*payoff i) =
      Real.exp shift*(∑ i, relativeFactor perturbation shift i*logitMass anchor i*payoff i) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [point,mul_assoc]
  have denominator : (∑ i, Real.exp (anchor i+perturbation i)) =
      Real.exp shift*(∑ i, relativeFactor perturbation shift i*logitMass anchor i) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => point i
  unfold softmaxWrite factorWrite factorMass
  simp only [one_mul,logitMass] at numerator denominator ⊢
  rw [numerator,denominator]
  exact mul_div_mul_left _ _ (Real.exp_pos shift).ne'

omit [Fintype I] in
theorem logit_interval_relative_factors (d : I → ℝ) (shift budget : ℝ)
    (interval : ∀ i, shift ≤ d i ∧ d i ≤ shift+budget) :
    inCube (Real.exp budget) (relativeFactor d shift) := by
  intro i
  refine ⟨?_,?_⟩
  · rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr (sub_nonneg.mpr (interval i).1)
  · exact Real.exp_le_exp.mpr (by linarith only [(interval i).2])

theorem logit_oscillation_relative_factors [Nonempty I] (d : I → ℝ) (budget : ℝ)
    (oscillation : ∀ i j, d i-d j ≤ budget) :
    ∃ shift : ℝ, inCube (Real.exp budget) (relativeFactor d shift) := by
  classical
  obtain ⟨i,_,minimum⟩ := Finset.exists_min_image Finset.univ d Finset.univ_nonempty
  refine ⟨d i, logit_interval_relative_factors d (d i) budget ?_⟩
  intro j
  exact ⟨minimum j (Finset.mem_univ j),by linarith only [oscillation j i]⟩

/-- All score vectors in an anchored oscillation envelope satisfy the certified strict upper threshold. -/
theorem softmax_oscillation_strict_exclusion [Nonempty I] (anchor perturbation payoff : I → ℝ)
    (budget target : ℝ) (oscillation : ∀ i j, perturbation i-perturbation j ≤ budget)
    (certificate : cubeSupport (Real.exp budget) (thresholdCoefficient (logitMass anchor) payoff target) < 0) :
    softmaxWrite (fun i => anchor i+perturbation i) payoff < target := by
  let i : I := Classical.choice inferInstance
  have rlo : 1 ≤ Real.exp budget := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr (by simpa only [sub_self] using oscillation i i)
  obtain ⟨shift,h⟩ := logit_oscillation_relative_factors perturbation budget oscillation
  rw [softmax_relative_factor_identity anchor perturbation payoff shift]
  have total : 0 < ∑ j, logitMass anchor j :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  exact (factor_cube_strict_threshold_iff (logitMass anchor) payoff _ _ rlo (fun j => (Real.exp_pos (anchor j)).le) total).mpr
    certificate _ h

/-- With independent score coordinates, every relaxed factor vector has a score witness. -/
theorem factor_cube_has_free_logit_lift (anchor payoff r : I → ℝ) (budget : ℝ)
    (legal : inCube (Real.exp budget) r) :
    ∃ d : I → ℝ, (∀ i j, d i-d j ≤ budget) ∧
      softmaxWrite (fun i => anchor i+d i) payoff = factorWrite (logitMass anchor) r payoff := by
  let d := fun i => Real.log (r i)
  have p (i : I) : 0 < r i := zero_lt_one.trans_le (legal i).1
  have low (i : I) : 0 ≤ d i := Real.log_nonneg (legal i).1
  have high (i : I) : d i ≤ budget :=
    (Real.log_le_log (p i) (legal i).2).trans_eq (Real.log_exp _)
  have eq : relativeFactor d 0 = r := by
    funext i
    simp only [relativeFactor,sub_zero,d,Real.exp_log (p i)]
  refine ⟨d,fun i j => by linarith only [high i,low j],?_⟩
  rw [softmax_relative_factor_identity anchor d payoff 0,eq]

theorem free_score_oscillation_strict_iff [Nonempty I] (anchor payoff : I → ℝ) (budget target : ℝ)
    (budgetNonneg : 0 ≤ budget) :
    (∀ d : I → ℝ, (∀ i j, d i-d j ≤ budget) →
      softmaxWrite (fun i => anchor i+d i) payoff < target) ↔
    cubeSupport (Real.exp budget) (thresholdCoefficient (logitMass anchor) payoff target) < 0 := by
  constructor
  · intro all
    have rlo : 1 ≤ Real.exp budget := by rw [← Real.exp_zero]; exact Real.exp_le_exp.mpr budgetNonneg
    have total : 0 < ∑ j, logitMass anchor j :=
      Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
    apply (factor_cube_strict_threshold_iff (logitMass anchor) payoff _ _ rlo (fun j => (Real.exp_pos (anchor j)).le) total).mp
    intro r legal
    obtain ⟨d,osc,value⟩ := factor_cube_has_free_logit_lift anchor payoff r budget legal
    rw [← value]
    exact all d osc
  · intro cert d osc
    exact softmax_oscillation_strict_exclusion anchor d payoff budget target osc cert

end KAM.ScoreCubeThreshold
