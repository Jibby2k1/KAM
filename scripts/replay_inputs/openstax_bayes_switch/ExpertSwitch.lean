import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

namespace ExpertSwitch

noncomputable def predictiveProduct (start : ℝ) : List ℝ → ℝ
  | [] => 1
  | mass :: later => mass / start * predictiveProduct mass later

def finalMass (start : ℝ) : List ℝ → ℝ
  | [] => start
  | mass :: later => finalMass mass later

theorem predictive_product_telescopes (start : ℝ) (hs : 0 < start)
    (later : List ℝ) (positive : ∀ mass ∈ later, 0 < mass) :
    predictiveProduct start later = finalMass start later / start := by
  induction later generalizing start with
  | nil => simp [predictiveProduct, finalMass, ne_of_gt hs]
  | cons mass tail ih =>
      have hm : 0 < mass := positive mass (by simp)
      have rest : ∀ x ∈ tail, 0 < x := by
        intro x hx
        exact positive x (by simp [hx])
      simp only [predictiveProduct, finalMass]
      rw [ih mass hm rest]
      field_simp [ne_of_gt hs, ne_of_gt hm]

def nextTrust (enter exit posterior : ℝ) : ℝ :=
  enter + (1 - enter - exit) * posterior

theorem transition_keeps_probability_in_bounds
    (enter exit posterior : ℝ)
    (hEnter : 0 ≤ enter) (hExit : 0 ≤ exit) (hSum : enter + exit ≤ 1)
    (hLower : 0 ≤ posterior) (hUpper : posterior ≤ 1) :
    0 ≤ nextTrust enter exit posterior ∧ nextTrust enter exit posterior ≤ 1 ∧
    enter ≤ nextTrust enter exit posterior ∧ nextTrust enter exit posterior ≤ 1 - exit := by
  have stay : 0 ≤ 1 - enter - exit := by linarith
  have low := mul_nonneg stay hLower
  have high := mul_le_mul_of_nonneg_left hUpper stay
  simp only [mul_one] at high
  unfold nextTrust
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩

theorem path_mass_bounds_log_loss
    (evidence pathLikelihood pathPrior : ℝ)
    (hPath : 0 < pathLikelihood) (hPrior : 0 < pathPrior)
    (included : pathPrior * pathLikelihood ≤ evidence) :
    -Real.log evidence ≤ -Real.log pathLikelihood - Real.log pathPrior := by
  have h := Real.log_le_log (mul_pos hPrior hPath) included
  rw [Real.log_mul (ne_of_gt hPrior) (ne_of_gt hPath)] at h
  linarith

end ExpertSwitch

#print axioms ExpertSwitch.predictive_product_telescopes
#print axioms ExpertSwitch.transition_keeps_probability_in_bounds
#print axioms ExpertSwitch.path_mass_bounds_log_loss
