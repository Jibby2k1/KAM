import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace KeyPenalty
noncomputable section
variable {d : ℕ}

def dot (q k : Fin d → ℝ) : ℝ := ∑ i, q i * k i
def sq (k : Fin d → ℝ) : ℝ := ∑ i, (k i)^2
def radial (q k : Fin d → ℝ) : ℝ := ∑ i, -((q i - k i)^2) / 2

theorem difference (q k l : Fin d → ℝ) :
    radial q k - radial q l = dot q k - dot q l - (sq k - sq l) / 2 := by
  unfold radial dot sq
  have h : 2 * (∑ i, -((q i - k i)^2) / 2) - 2 * (∑ i, -((q i - l i)^2) / 2) =
      2 * (∑ i, q i * k i) - 2 * (∑ i, q i * l i) - ((∑ i, (k i)^2) - (∑ i, (l i)^2)) := by
    simp only [two_mul, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  linarith

theorem equal_length (q k l : Fin d → ℝ) (h : sq k = sq l) :
    radial q k - radial q l = dot q k - dot q l := by
  rw [difference,h]
  ring

theorem reversal (q k l : Fin d → ℝ) :
    radial q k < radial q l ↔ 2 * (dot q k - dot q l) < sq k - sq l := by
  have h := difference q k l
  constructor <;> intro a <;> linarith

end
end KeyPenalty
#print axioms KeyPenalty.difference
#print axioms KeyPenalty.equal_length
#print axioms KeyPenalty.reversal
