import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace PoolGeometry

theorem joint_le_independent (a b t u : ℝ) :
    max (a+t) (b+u) ≤ max a b + max t u := by
  apply max_le
  · exact add_le_add (le_max_left a b) (le_max_left t u)
  · exact add_le_add (le_max_right a b) (le_max_right t u)

theorem shared_max_has_no_gain (a b t u : ℝ) (hs : b ≤ a) (ht : u ≤ t) :
    max a b + max t u = max (a+t) (b+u) := by
  rw [max_eq_left hs, max_eq_left ht, max_eq_left (add_le_add hs ht)]

theorem crossed_gain_is_smaller_deficit (a b t u : ℝ) (hs : b ≤ a) (ht : t ≤ u) :
    max a b + max t u - max (a+t) (b+u) = min (a-b) (u-t) := by
  rw [max_eq_left hs, max_eq_right ht]
  rcases le_total (a+t) (b+u) with h | h
  · rw [max_eq_right h, min_eq_left (by linarith)]
    linarith
  · rw [max_eq_left h, min_eq_right (by linarith)]
    linarith

end PoolGeometry

#print axioms PoolGeometry.joint_le_independent
#print axioms PoolGeometry.shared_max_has_no_gain
#print axioms PoolGeometry.crossed_gain_is_smaller_deficit
