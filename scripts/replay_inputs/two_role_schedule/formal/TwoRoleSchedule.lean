import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.TwoRoleSchedule

noncomputable section

/-- A dual mixture is an upper bound on the weaker of two role margins. -/
def blend (weight left right : ℝ) : ℝ := weight * left + (1 - weight) * right

theorem minimum_le_convex_blend (weight left right : ℝ)
    (nonnegative : 0 ≤ weight) (atMostOne : weight ≤ 1) :
    min left right ≤ blend weight left right := by
  have ha := mul_nonneg nonnegative (sub_nonneg.mpr (min_le_left left right))
  have hb := mul_nonneg (sub_nonneg.mpr atMostOne) (sub_nonneg.mpr (min_le_right left right))
  unfold blend
  nlinarith only [ha, hb]

/-- A feasible point with tight dual support and equal role values certifies
    the robust maximum over the entire feasible set. -/
theorem simultaneous_role_certificate {Point : Type*} (feasible : Point → Prop)
    (left right : Point → ℝ) (candidate : Point) (weight : ℝ)
    (nonnegative : 0 ≤ weight) (atMostOne : weight ≤ 1)
    (candidate_feasible : feasible candidate)
    (support : ∀ x, feasible x →
      blend weight (left x) (right x) ≤ blend weight (left candidate) (right candidate))
    (equal_roles : left candidate = right candidate) :
    feasible candidate ∧ ∀ x, feasible x → min (left x) (right x) ≤ left candidate := by
  refine ⟨candidate_feasible, ?_⟩
  intro x hx
  calc
    min (left x) (right x) ≤ blend weight (left x) (right x) :=
      minimum_le_convex_blend _ _ _ nonnegative atMostOne
    _ ≤ blend weight (left candidate) (right candidate) := support x hx
    _ = left candidate := by unfold blend; rw [← equal_roles]; ring

/-- A paired fractional swap with normalized weights is exactly one draw from
    two adjacent complete schedules at the level of any additive observable. -/
theorem single_swap_mixture (weight fixed first second : ℝ) :
    fixed + weight * first + (1 - weight) * second =
      blend weight (fixed + first) (fixed + second) := by
  unfold blend
  ring

/-- If all other row weights are integer and the total is an integer, two
    interior row weights must complement each other. -/
theorem two_interior_balance (m : ℤ) (p q : ℝ)
    (p0 : 0 < p) (p1 : p < 1) (q0 : 0 < q) (q1 : q < 1)
    (hs : p + q = (m : ℝ)) : p + q = 1 := by
  have low : (0 : ℝ) < (m : ℝ) := by linarith
  have high : (m : ℝ) < (2 : ℝ) := by linarith
  have lo : 0 < m := by exact_mod_cast low
  have hi : m < 2 := by exact_mod_cast high
  have eq : m = 1 := by omega
  rw [eq] at hs
  exact_mod_cast hs

/-- With three fractional coordinates there is a nonzero direction preserving
    both row count and relative role projection. -/
theorem three_coordinate_kernel (a b c : ℝ) :
    ∃ u v w : ℝ, u + v + w = 0 ∧ a*u + b*v + c*w = 0 ∧ (u ≠ 0 ∨ v ≠ 0 ∨ w ≠ 0) := by
  by_cases hab : a = b
  · rw [hab]
    exact ⟨1, -1, 0, by norm_num, by ring, Or.inl one_ne_zero⟩
  · refine ⟨b-c, c-a, a-b, by ring, by ring, Or.inr (Or.inr ?_)⟩
    exact sub_ne_zero.mpr hab

/-- Along a row-count and role-difference preserving direction, both role
    margins change by the same amount, so a sign can preserve the objective. -/
theorem equal_change_preserves_minimum (left right dl dr : ℝ) (equal_change : dl = dr) :
    min (left + dl) (right + dr) = min left right + dl := by
  rw [← equal_change]
  exact min_add_add_right left right dl

/-- The same pair of singleton schedules can each fail one role while their
    half-weight fit strictly succeeds on both declared real comparisons. -/
theorem strict_two_role_mixture_gap :
    min (4 : ℝ) (-1) = -1 ∧ min (-1 : ℝ) 4 = -1 ∧
    min (blend (1/2) 4 (-1)) (blend (1/2) (-1) 4) = (3/2 : ℝ) := by
  norm_num [blend, min_def]

end

end KAM.TwoRoleSchedule
