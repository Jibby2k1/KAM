import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Balance

noncomputable def radius (q k : ℝ) := Real.sqrt (q*k)

theorem invariant (c q k : ℝ) (hc : 0 < c) :
    radius (c*q) (k/c) = radius q k := by
  unfold radius
  rw [show c*q*(k/c) = q*k by field_simp]

theorem length (q k : ℝ) (hq : 0 < q) (hk : 0 < k) :
    radius q k ^ 2 = q*k := Real.sq_sqrt (mul_pos hq hk).le

theorem clipping (c q k g : ℝ) (hc : 0 < c) (hq : 0 < q) (hk : 0 < k) :
    ((c*q) / radius (c*q) (k/c)) * (g/c) = (q / radius q k)*g := by
  have hp : 0 < radius q k := Real.sqrt_pos.mpr (mul_pos hq hk)
  rw [invariant c q k hc]
  field_simp

theorem excess (c q k : ℝ) (hc : 0 < c) :
    (c*q)^2 + (k/c)^2 - 2*q*k = (c*q-k/c)^2 := by
  field_simp
  ring

theorem minimum (c q k : ℝ) (hc : 0 < c) :
    2*q*k ≤ (c*q)^2 + (k/c)^2 := by
  linarith [excess c q k hc, sq_nonneg (c*q-k/c)]

theorem attain (q k : ℝ) (hq : 0 < q) (hk : 0 < k) :
    ∃ c : ℝ, 0 < c ∧ c*q = radius q k ∧ k/c = radius q k := by
  have hp : 0 < radius q k := Real.sqrt_pos.mpr (mul_pos hq hk)
  refine ⟨radius q k / q, div_pos hp hq, ?_, ?_⟩
  · field_simp
  · have h := length q k hq hk
    field_simp
    nlinarith

#print axioms invariant
#print axioms length
#print axioms clipping
#print axioms excess
#print axioms minimum
#print axioms attain
end Balance
