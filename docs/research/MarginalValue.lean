import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace MarginalValue

/-- The exact displacement of a normalized head read when one record
is added. The formula holds coordinatewise for a vector value. -/
theorem add_read (mass weight read value : ℝ) (h : mass + weight ≠ 0) :
    (mass * read + weight * value) / (mass + weight) - read =
      (weight / (mass + weight)) * (value - read) := by
  field_simp [h]
  ring

/-- The exact displacement after deleting one record already in the
read. When weight / mass is p, the multiplier is p / (1 - p). -/
theorem remove_read (mass weight read value : ℝ) (h : mass - weight ≠ 0) :
    (mass * read - weight * value) / (mass - weight) - read =
      (weight / (mass - weight)) * (read - value) := by
  field_simp [h]
  ring

/-- Add and remove arbitrary disjoint groups of records. This form
also covers tied scores whose selected sets are not nested. -/
theorem replace_read (mass addMass removeMass read addValue removeValue : ℝ)
    (h : mass + addMass - removeMass ≠ 0) :
    (mass * read + addValue - removeValue) / (mass + addMass - removeMass) - read =
      ((addValue - addMass * read) - (removeValue - removeMass * read)) /
        (mass + addMass - removeMass) := by
  field_simp [h]
  ring

/-- Strictly descending positive attention weights can still produce
one harmful read followed by a helpful one for any strictly increasing
utility of the scalar read. The head starts at 0 and appends values
-3 and 8 at weights 2 and 1 under an original mass of 4. -/
theorem complementary_reads (utility : ℝ → ℝ) (increasing : StrictMono utility) :
    utility ((4 * 0 + 2 * (-3)) / (4 + 2)) < utility (0 / 4) ∧
    utility (0 / 4) < utility ((4 * 0 + 2 * (-3) + 1 * 8) / (4 + 2 + 1)) := by
  constructor <;> apply increasing <;> norm_num

end MarginalValue

#print axioms MarginalValue.add_read
#print axioms MarginalValue.remove_read
#print axioms MarginalValue.replace_read
#print axioms MarginalValue.complementary_reads
