import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace CountBackoff

noncomputable def posterior (hits total strength prior : ℝ) : ℝ :=
  (hits + strength * prior) / (total + strength)

/-- An order with no observations leaves the preceding distribution intact. -/
theorem zero_matches (strength prior : ℝ) (h : strength ≠ 0) :
    posterior 0 0 strength prior = prior := by
  unfold posterior
  field_simp [h]
  ring

/-- The posterior's coordinate change is driven by the excess observed
count over that predicted by the preceding distribution. -/
theorem posterior_delta (x n s p : ℝ) (h : n+s ≠ 0) :
    posterior x n s p - p = (x-n*p)/(n+s) := by
  unfold posterior
  field_simp [h]
  ring

/-- At fixed smoothing mass, adding a distractor dilutes the probability
of a token whose count remains fixed. -/
theorem distractor_dilution (x n s p extra : ℝ)
    (h : 0 < n+s) (he : 0 < extra) (hm : 0 < x+s*p) :
    posterior x (n+extra) s p < posterior x n s p := by
  unfold posterior
  have hnew : 0 < n+extra+s := by linarith
  apply (div_lt_div_iff₀ hnew h).2
  nlinarith [mul_pos he hm]

end CountBackoff

#print axioms CountBackoff.zero_matches
#print axioms CountBackoff.posterior_delta
#print axioms CountBackoff.distractor_dilution
