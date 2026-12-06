import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith

namespace ShortlistOddsGradient

noncomputable section

def normalizer (base shift : ℝ) : ℝ := 1 - base + base * Real.exp shift

def mass (base shift : ℝ) : ℝ := base * Real.exp shift / normalizer base shift

/-- Bernoulli negative log loss for an odds tilt, up to a constant that depends
only on the original mass and observed event. -/
def shiftedLoss (base event shift : ℝ) : ℝ :=
  Real.log (normalizer base shift) - event * shift

theorem normalizer_pos {base : ℝ} (h0 : 0 < base) (h1 : base < 1) (shift : ℝ) :
    0 < normalizer base shift := by
  unfold normalizer
  exact add_pos (sub_pos.mpr h1) (mul_pos h0 (Real.exp_pos _))

theorem mass_bounds {base : ℝ} (h0 : 0 < base) (h1 : base < 1) (shift : ℝ) :
    0 < mass base shift ∧ mass base shift < 1 := by
  have p := normalizer_pos h0 h1 shift
  refine ⟨div_pos (mul_pos h0 (Real.exp_pos _)) p, ?_⟩
  unfold mass
  apply (div_lt_iff₀ p).2
  unfold normalizer
  linarith

/-- The log-score gradient is predicted membership probability minus the event.
The conditional token probabilities do not appear in this derivative. -/
theorem shiftedLoss_derivative {base : ℝ} (h0 : 0 < base) (h1 : base < 1)
    (event shift : ℝ) :
    HasDerivAt (shiftedLoss base event) (mass base shift - event) shift := by
  have normalizerDeriv :
      HasDerivAt (normalizer base) (base * Real.exp shift) shift := by
    have h := (Real.hasDerivAt_exp shift).const_mul base
    simpa only [normalizer] using h.const_add (1-base)
  have logDerivative :
      HasDerivAt (fun t => Real.log (normalizer base t)) (mass base shift) shift := by
    simpa only [mass] using normalizerDeriv.log (normalizer_pos h0 h1 shift).ne'
  have eventDerivative : HasDerivAt (fun t : ℝ => event * t) event shift := by
    simpa only [mul_one] using (hasDerivAt_id shift).const_mul event
  exact logDerivative.sub eventDerivative

end

#print axioms normalizer_pos
#print axioms mass_bounds
#print axioms shiftedLoss_derivative

end ShortlistOddsGradient
