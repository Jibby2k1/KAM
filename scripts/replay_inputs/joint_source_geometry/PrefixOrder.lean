import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace PrefixOrder

noncomputable def mean2 (x y : ℝ) : ℝ := (x+y)/2

noncomputable def recurrence2 (a x y : ℝ) : ℝ := a*x+y

/-- For any downstream map, an average transmits no information about a swap. -/
theorem pooled_collision {Y : Type*} (f : ℝ → Y) (x y : ℝ) :
    f (mean2 x y) = f (mean2 y x) := by
  unfold mean2
  rw [add_comm x y]

/-- A scalar recurrence started at zero retains the order through lag weighting. -/
theorem recurrence_swap (a x y : ℝ) :
    recurrence2 a x y - recurrence2 a y x = (a-1)*(x-y) := by
  unfold recurrence2
  ring

theorem recurrence_distinguishes (a x y : ℝ) (ha : a ≠ 1) (hx : x ≠ y) :
    recurrence2 a x y ≠ recurrence2 a y x := by
  intro h
  have hgap := recurrence_swap a x y
  rw [h, sub_self] at hgap
  exact (mul_ne_zero (sub_ne_zero.mpr ha) (sub_ne_zero.mpr hx)) hgap.symm

end PrefixOrder

#print axioms PrefixOrder.pooled_collision
#print axioms PrefixOrder.recurrence_swap
#print axioms PrefixOrder.recurrence_distinguishes
