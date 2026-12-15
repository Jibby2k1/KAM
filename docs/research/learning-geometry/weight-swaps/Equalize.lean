import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Equalize
theorem coin (m k : ℝ) (hm : 0 ≤ m) (hk : 0 < k) (h : m ≤ k) :
    0 ≤ m/k ∧ m/k ≤ 1 := by
  exact ⟨div_nonneg hm hk.le, (div_le_one hk).mpr h⟩

theorem cost (m k r : ℝ) (hk : 0 < k) :
    m/k * (k+r) + (1-m/k)*0 = m + m/k*r := by
  field_simp
  ring

theorem contrast (m h k x y : ℝ) (hh : 0 < h) (hk : 0 < k) :
    m/h * (h+x) - m/k * (k+y) = m/h*x - m/k*y := by
  have a := cost m h x hh
  have b := cost m k y hk
  linarith
end Equalize
#print axioms Equalize.coin
#print axioms Equalize.cost
#print axioms Equalize.contrast
