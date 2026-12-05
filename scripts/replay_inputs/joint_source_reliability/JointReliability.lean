import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

namespace JointReliability

-- Coordinates are the means of the two signs and of their product.
def truth (a b c d : ℝ) : ℝ := a + b - c - d
def orientation (a b c d : ℝ) : ℝ := a - b + c - d
def parity (a b c d : ℝ) : ℝ := a - b - c + d

theorem positive_cell_recovery (a b c d : ℝ) (h : a + b + c + d = 1) :
    (1 + truth a b c d + orientation a b c d + parity a b c d) / 4 = a := by
  unfold truth orientation parity
  linarith

def parallel (x y : ℝ) : ℝ := x * y
noncomputable def tiltTruth (x y z κ : ℝ) : ℝ := (x + κ * z) / (1 + κ * y)

-- Product projection cannot transmit an orientation-only observation to truth.
theorem projected_truth_unchanged (x y κ : ℝ) (h : 1 + κ * y ≠ 0) :
    tiltTruth x y (parallel x y) κ = x := by
  unfold tiltTruth parallel
  apply (div_eq_iff h).2
  ring

-- The exact effect is the signed covariance times normalized audit strength.
theorem orientation_audit_covariance (x y z κ : ℝ) (h : 1 + κ * y ≠ 0) :
    tiltTruth x y z κ - x = κ * (z - x * y) / (1 + κ * y) := by
  unfold tiltTruth
  field_simp [h]
  ring

-- Same marginals, opposite dependence. An orientation audit separates the states.
theorem marginal_collision :
    let a : ℝ := 1 / 2
    truth a 0 0 a = truth 0 a a 0 ∧
    orientation a 0 0 a = orientation 0 a a 0 ∧
    tiltTruth (truth a 0 0 a) (orientation a 0 0 a) (parity a 0 0 a) a
    - tiltTruth (truth 0 a a 0) (orientation 0 a a 0) (parity 0 a a 0) a = 1 := by
  norm_num [truth, orientation, parity, tiltTruth]

-- The independent truth flip and common-orientation transition scale covariance.
theorem transition_covariance (x y z keepTruth keepC center : ℝ) :
    keepTruth * (keepC * z + (1 - keepC) * center * x)
      - (keepTruth * x) * (keepC * y + (1 - keepC) * center)
    = keepTruth * keepC * (z - x * y) := by
  ring

end JointReliability

#print axioms JointReliability.positive_cell_recovery
#print axioms JointReliability.projected_truth_unchanged
#print axioms JointReliability.orientation_audit_covariance
#print axioms JointReliability.marginal_collision
#print axioms JointReliability.transition_covariance
