import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
namespace Exposure
noncomputable section
def paired (a b c d : ℝ) := (a+d-b-c)/2
theorem nuisance (a b c d m n x y : ℝ) :
    paired (a+m+x) (b+m+y) (c+n+x) (d+n+y) = paired a b c d := by
  unfold paired
  ring
theorem unique (f : ℝ → ℝ → ℝ → ℝ → ℝ)
    (invariance : ∀ a b c d m n x y,
      f (a+m+x) (b+m+y) (c+n+x) (d+n+y) = f a b c d)
    (scale : ∀ t, f 0 0 0 t = t/2) (a b c d : ℝ) :
    f a b c d = paired a b c d := by
  rw [← invariance a b c d (-a) (-c) 0 (a-b)]
  rw [show a + -a + 0 = 0 by ring, show b + -a + (a-b) = 0 by ring,
      show c + -c + 0 = 0 by ring, scale]
  unfold paired
  ring
theorem gap (a b c d e f g h : ℝ) :
    paired (e-a) (f-b) (g-c) (h-d) =
      ((b+c)/2-(a+d)/2) - ((f+g)/2-(e+h)/2) := by
  unfold paired
  ring
theorem winner (a b c d : ℝ) : 0 < paired a b c d ↔ b+c < a+d := by
  unfold paired
  constructor <;> intro h <;> linarith
theorem flip (a b c d : ℝ) : paired b a d c = -paired a b c d := by
  unfold paired
  ring
end
end Exposure
#print axioms Exposure.nuisance
#print axioms Exposure.unique
#print axioms Exposure.gap
#print axioms Exposure.winner
#print axioms Exposure.flip
