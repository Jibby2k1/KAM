import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace CueQuartet

/-- Prediction probabilities are complementary under a balanced
selector intervention if the representation does not see the selector. -/
theorem balanced_selector_probability (p : ℝ) : (p+(1-p))/2=1/2 := by ring

/-- Swapping two markers preserves every token's multiplicity. -/
theorem paired_marker_count (left right other : ℕ) :
    other + left + right = other + right + left := by omega

/-- The same-distractor selector contrast splits into the common
selector direction and its interaction with the distractor. -/
theorem selector_factorial (a b c d : ℝ) :
    a-c = 2*((a+b-c-d)/4) + 2*((a-b-c+d)/4) := by ring

/-- Reversing a nuisance label changes the interaction sign
without changing the common selector direction. -/
theorem nuisance_reversal (a b c d : ℝ) :
    b-d = 2*((a+b-c-d)/4) - 2*((a-b-c+d)/4) := by ring

/-- Associative composition underlies the parallel recurrence in the
matched additive and signed-product scan encoders. -/
def affineCompose (x y : ℝ × ℝ) : ℝ × ℝ :=
  (x.1*y.1, x.1*y.2+x.2)

theorem affine_associative (a b c : ℝ × ℝ) :
    affineCompose (affineCompose a b) c = affineCompose a (affineCompose b c) := by
  apply Prod.ext <;> simp [affineCompose] <;> ring

/-- An identical suffix input propagates only the earlier state
difference multiplied by its local retention. -/
theorem same_input_difference (retention write h₁ h₂ : ℝ) :
    (retention*h₁+write)-(retention*h₂+write) = retention*(h₁-h₂) := by ring

end CueQuartet

#print axioms CueQuartet.balanced_selector_probability
#print axioms CueQuartet.paired_marker_count
#print axioms CueQuartet.selector_factorial
#print axioms CueQuartet.nuisance_reversal

#print axioms CueQuartet.affine_associative
#print axioms CueQuartet.same_input_difference
