import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace ReceiverInformation

/-- The copy responsibility differs from the prior gate by a signed
comparison of the two endpoints on the observed target. -/
theorem responsibility_residual (p q a : ℝ) (h : (1-a)*p+a*q ≠ 0) :
    a*q/((1-a)*p+a*q) - a = a*(1-a)*(q-p)/((1-a)*p+a*q) := by
  field_simp [h]
  ring

/-- An endpoint that gives the observed target zero mass receives zero
posterior copy credit even when the gate assigns it positive prior mass. -/
theorem no_copy_credit (p a : ℝ) :
    a*0/((1-a)*p+a*0) = 0 := by simp

/-- The increase in candidate-set mass equals the copy weight times the
local mass originally lying outside the candidate set. -/
theorem support_mass_increment (a m : ℝ) :
    (1-a)*m+a-m = a*(1-m) := by ring

/-- The pointwise log-probability gain is a set-membership term plus a
term for relative probability inside the observed membership class. -/
theorem factor_log_gain (p q pMass qMass : ℝ)
    (hp : 0 < p) (hq : 0 < q) (hpMass : 0 < pMass) (hqMass : 0 < qMass) :
    Real.log q - Real.log p =
    (Real.log qMass - Real.log pMass) +
      (Real.log (q/qMass) - Real.log (p/pMass)) := by
  rw [Real.log_div hq.ne' hqMass.ne', Real.log_div hp.ne' hpMass.ne']
  ring

-- This identity yields the missing-information formula after averaging
-- over the mixture, where mean posterior copy responsibility equals a.
theorem bernoulli_variance_split (r a : ℝ) :
    r*(1-r)+(r-a)^2 = a*(1-a)+(1-2*a)*(r-a) := by ring

/-- A factorized prediction assigns exactly the separately chosen mass
across the candidate set and its complement when both are normalized. -/
theorem factorized_total_mass (mass inner outside localInside copyInside : ℝ)
    (hOut : outside = 1) (hLocal : localInside = 1) (hCopy : copyInside = 1) :
    (1-mass)*outside + mass*((1-inner)*localInside+inner*copyInside) = 1 := by
  rw [hOut, hLocal, hCopy]
  ring

end ReceiverInformation

#print axioms ReceiverInformation.responsibility_residual
#print axioms ReceiverInformation.no_copy_credit
#print axioms ReceiverInformation.support_mass_increment
#print axioms ReceiverInformation.factor_log_gain

#print axioms ReceiverInformation.bernoulli_variance_split
#print axioms ReceiverInformation.factorized_total_mass
