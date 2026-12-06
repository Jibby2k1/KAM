import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace SupportPreservingRead

open scoped BigOperators

variable {Token : Type*} [DecidableEq Token]

def read (base vote : Token → ℝ) (s : Finset Token) (gate : ℝ) (x : Token) : ℝ :=
  if x ∈ s then (1 - gate) * base x + gate * (∑ z ∈ s, base z) * vote x else base x

theorem outside_support (base vote : Token → ℝ) (s : Finset Token) (gate : ℝ)
    (x : Token) (hx : x ∉ s) :
    read base vote s gate x = base x := by
  simp [read, hx]

theorem nonnegative (base vote : Token → ℝ) (s : Finset Token) (gate : ℝ)
    (hbase : ∀ x, 0 ≤ base x) (hvote : ∀ x, 0 ≤ vote x)
    (hg0 : 0 ≤ gate) (hg1 : gate ≤ 1) (x : Token) :
    0 ≤ read base vote s gate x := by
  by_cases hx : x ∈ s
  · rw [read, if_pos hx]
    exact add_nonneg (mul_nonneg (sub_nonneg.mpr hg1) (hbase x))
      (mul_nonneg (mul_nonneg hg0 (Finset.sum_nonneg fun z _ => hbase z)) (hvote x))
  · simpa [outside_support base vote s gate x hx] using hbase x

/-- Reallocating only the original support budget preserves total probability. -/
theorem mass_conserved [Fintype Token] (base vote : Token → ℝ) (s : Finset Token) (gate : ℝ)
    (hvote : ∑ x ∈ s, vote x = 1) :
    ∑ x, read base vote s gate x = ∑ x, base x := by
  have pointwise (x : Token) :
      read base vote s gate x = base x +
        if x ∈ s then gate * ((∑ z ∈ s, base z) * vote x - base x) else 0 := by
    by_cases hx : x ∈ s
    · simp [read, hx]
      ring
    · simp [read, hx]
  simp only [pointwise, Finset.sum_add_distrib]
  suffices contribution :
      (∑ x, if x ∈ s then gate * ((∑ z ∈ s, base z) * vote x - base x) else 0) = 0 by
    rw [contribution, add_zero]
  rw [← Finset.sum_filter]
  have filter : Finset.univ.filter (fun x : Token => x ∈ s) = s := by
    ext x
    simp
  rw [filter, ← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.mul_sum, hvote]
  ring

/-- A token gains probability exactly when the proposal gives it more mass
than the base conditional distribution on the selected support. -/
theorem gain_threshold (base vote : Token → ℝ) (s : Finset Token) (gate : ℝ)
    (x : Token) (hx : x ∈ s) (hg : 0 < gate) (hm : 0 < ∑ z ∈ s, base z) :
    base x < read base vote s gate x ↔ base x / (∑ z ∈ s, base z) < vote x := by
  rw [div_lt_iff₀ hm, mul_comm (vote x), ← sub_pos, read, if_pos hx]
  have rewrite :
      (1 - gate) * base x + gate * (∑ z ∈ s, base z) * vote x - base x =
        gate * ((∑ z ∈ s, base z) * vote x - base x) := by ring
  rw [rewrite, mul_pos_iff, sub_pos]
  simp [hg, not_lt_of_ge hg.le]

#print axioms outside_support
#print axioms nonnegative
#print axioms mass_conserved
#print axioms gain_threshold

end SupportPreservingRead
