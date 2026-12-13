import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section

open Finset

namespace TurnBound

-- The degenerate indicator takes precedence over the low cosine indicator.
def bad (t c : ℝ) (z : Bool) : ℝ := if z then 0 else if c < t then 1 else 0
def missing (z : Bool) : ℝ := if z then 1 else 0

theorem point (t c : ℝ) (z : Bool) (hc : -1 ≤ c) (hz : z = true → c = 0) :
    t - c ≤ (1+t) * bad t c z + t * missing z := by
  cases z
  · simp only [bad, missing, Bool.false_eq_true, if_false]
    split <;> linarith
  · simp [bad, missing, hz rfl]

theorem bound {α : Type} (s : Finset α) (t m δ Z : ℝ)
    (c : α → ℝ) (z : α → Bool) (ht : 0 ≤ t) (hn : 0 < (s.card : ℝ))
    (hc : ∀ i ∈ s, -1 ≤ c i) (hz : ∀ i ∈ s, z i = true → c i = 0)
    (hmean : ∑ i ∈ s, c i ≤ s.card * (m + δ))
    (hmiss : ∑ i ∈ s, missing (z i) ≤ s.card * Z) :
    (t - m - δ - t * Z) / (1+t) ≤ (∑ i ∈ s, bad t (c i) (z i)) / s.card := by
  have h := sum_le_sum (s := s) (fun i hi => point t (c i) (z i) (hc i hi) (hz i hi))
  rw [sum_sub_distrib, sum_const, nsmul_eq_mul, sum_add_distrib,
    ← mul_sum, ← mul_sum] at h
  rw [div_le_div_iff₀ (by linarith : 0 < 1 + t) hn]
  linarith only [h, hmean, mul_le_mul_of_nonneg_left hmiss ht]

#print axioms point
#print axioms bound
end TurnBound
