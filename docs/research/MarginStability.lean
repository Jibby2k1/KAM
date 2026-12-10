import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.MarginStability

/-- A common additive score error cancels in the pairwise margin. -/
theorem shared_error_cancels (a b shift : ℝ) :
    (a + shift) - (b + shift) = a - b := by ring

/-- Control the two endpoints to control their score difference. -/
theorem margin_error_bound (a b a' b' ea eb : ℝ)
    (ha : |a' - a| ≤ ea) (hb : |b' - b| ≤ eb) :
    |(a' - b') - (a - b)| ≤ ea + eb := by
  have h : (a' - b') - (a - b) = (a' - a) + (-(b' - b)) := by ring
  rw [h]
  calc
    |(a' - a) + (-(b' - b))| ≤ |a' - a| + |-(b' - b)| := abs_add_le _ _
    _ = |a' - a| + |b' - b| := by rw [abs_neg]
    _ ≤ ea + eb := add_le_add ha hb

/-- A preference survives arbitrary endpoint errors if the original margin
strictly exceeds their total bound. -/
theorem preference_survives (a b a' b' ea eb : ℝ)
    (ha : |a' - a| ≤ ea) (hb : |b' - b| ≤ eb)
    (gap : ea + eb < a - b) : b' < a' := by
  have bound := margin_error_bound a b a' b' ea eb ha hb
  have lower := (abs_le.mp bound).1
  linarith

/-- At the boundary the larger score can become tied. -/
theorem equality_can_tie :
    ∃ a b a' b' : ℝ, a - b = 2 ∧ |a' - a| = 1 ∧ |b' - b| = 1 ∧ a' = b' := by
  refine ⟨2, 0, 1, 1, ?_⟩
  norm_num

end KAM.MarginStability

#print axioms KAM.MarginStability.shared_error_cancels
#print axioms KAM.MarginStability.margin_error_bound
#print axioms KAM.MarginStability.preference_survives
#print axioms KAM.MarginStability.equality_can_tie
