import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace SoftMassHardRank

/-- If there are k identical wrong candidates, the shortlist contains a
positive before the change and no positive after. The normalized positive
mass increases even though no wrong weight changes and there are no ties
between a correct and a wrong candidate. -/
theorem counterexample_all_positive_shortlist_sizes (k : ℕ) (hk : 0 < k) :
    ∃ a₀ b₀ a₁ b₁ w : ℝ,
      0 < a₀ ∧ 0 < b₀ ∧ 0 < a₁ ∧ 0 < b₁ ∧ 0 < w ∧
      w < a₀ ∧ a₁ < w ∧ b₁ < w ∧
      (a₀ + b₀) / (a₀ + b₀ + (k : ℝ) * w) <
        (a₁ + b₁) / (a₁ + b₁ + (k : ℝ) * w) := by
  refine ⟨11, 1 / 10, 99 / 10, 98 / 10, 10, by norm_num, by norm_num,
    by norm_num, by norm_num, by norm_num, by norm_num, by norm_num,
    by norm_num, ?_⟩
  have h : 0 < (k : ℝ) := by exact_mod_cast hk
  rw [div_lt_div_iff₀ (by linarith) (by linarith)]
  nlinarith

/-- Under independent updates, a positive candidate whose weight only
increases preserves every strict ranking it already holds over a wrong
candidate whose weight only decreases. -/
theorem preserves_positive_win (positive oldWrong newPositive newWrong : ℝ)
    (oldWin : oldWrong < positive) (p : positive ≤ newPositive)
    (w : newWrong ≤ oldWrong) : newWrong < newPositive :=
  lt_of_le_of_lt w (lt_of_lt_of_le oldWin p)

#print axioms counterexample_all_positive_shortlist_sizes
#print axioms preserves_positive_win

end SoftMassHardRank
