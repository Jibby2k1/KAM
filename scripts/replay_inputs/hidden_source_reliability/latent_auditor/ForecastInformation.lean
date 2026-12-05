import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

namespace ForecastInformation

noncomputable def entropy (p : ℝ) : ℝ :=
  -p * Real.log p - (1 - p) * Real.log (1 - p)

noncomputable def kl (p q : ℝ) : ℝ :=
  p * (Real.log p - Real.log q) +
  (1 - p) * (Real.log (1 - p) - Real.log (1 - q))

/-- With the visible history fixed, the Bayes gain from revealing a binary
latent variable is the entropy drop, or the mean conditional KL. -/
theorem value_of_reveal (w a b q : ℝ) (hq : q = (1 - w) * a + w * b) :
    entropy q - ((1 - w) * entropy a + w * entropy b) =
      (1 - w) * kl a q + w * kl b q := by
  unfold entropy kl
  rw [hq]
  ring

end ForecastInformation
#print axioms ForecastInformation.value_of_reveal
