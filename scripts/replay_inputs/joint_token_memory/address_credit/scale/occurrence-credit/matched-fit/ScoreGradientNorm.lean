import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum

namespace ScoreGradientNorm

def normSq (x : ℝ × ℝ) : ℝ := x.1^2 + x.2^2

def pullback (a b : ℝ) (g : ℝ × ℝ) : ℝ × ℝ :=
  (a * g.1, b * g.2)

/-- Two unit score directions can have different squared norms under a diagonal pullback. -/
theorem equal_score_norm_unequal_parameter_norm (a b : ℝ) (h : a^2 ≠ b^2) :
    normSq (1, 0) = normSq (0, 1) ∧
    normSq (pullback a b (1, 0)) ≠ normSq (pullback a b (0, 1)) := by
  constructor
  · norm_num [normSq]
  · simpa [normSq, pullback] using h

end ScoreGradientNorm

#print axioms ScoreGradientNorm.equal_score_norm_unequal_parameter_norm
