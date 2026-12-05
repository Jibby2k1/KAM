import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace NuisanceFrontier

/-- Nonnegative magnitudes of the in-span and orthogonal parts of a unit-budget edit. -/
def Admissible (cap x y : ℝ) : Prop :=
  0 ≤ x ∧ 0 ≤ y ∧ x ≤ cap ∧ x ^ 2 + y ^ 2 ≤ 1

noncomputable def best (a b cap : ℝ) : ℝ :=
  if a ≤ cap then 1 else a * cap + b * Real.sqrt (1 - cap ^ 2)

private theorem unitDot (u v x y : ℝ) (circle : u ^ 2 + v ^ 2 = 1)
    (disk : x ^ 2 + y ^ 2 ≤ 1) : u * x + v * y ≤ 1 := by
  have square : (u * x + v * y) ^ 2 ≤ 1 := calc
    (u * x + v * y) ^ 2 =
        (u ^ 2 + v ^ 2) * (x ^ 2 + y ^ 2) - (u * y - v * x) ^ 2 := by ring
    _ ≤ (u ^ 2 + v ^ 2) * (x ^ 2 + y ^ 2) := sub_le_self _ (sq_nonneg _)
    _ ≤ 1 := by rw [circle, one_mul]; exact disk
  by_contra! high
  have diff := mul_pos (sub_pos.mpr high) (show 0 < u * x + v * y + 1 by linarith only [high])
  nlinarith only [diff, square]

private theorem unitFirst (a b : ℝ) (unit : a ^ 2 + b ^ 2 = 1) : a ≤ 1 := by
  simpa using unitDot a b 1 0 unit (by norm_num)

private theorem capHeight (a b cap : ℝ) (unit : a ^ 2 + b ^ 2 = 1)
    (cap0 : 0 ≤ cap) (inside : cap < a) :
    0 < Real.sqrt (1 - cap ^ 2) ∧ cap ^ 2 + (Real.sqrt (1 - cap ^ 2)) ^ 2 = 1 := by
  have below := lt_of_lt_of_le inside (unitFirst a b unit)
  have margin := mul_pos (sub_pos.mpr below) (show 0 < 1 + cap by linarith only [cap0])
  have positive : 0 < 1 - cap ^ 2 := by nlinarith only [margin]
  exact ⟨Real.sqrt_pos.2 positive, by rw [Real.sq_sqrt positive.le]; ring⟩

private theorem favorableSlope (a b cap h : ℝ)
    (ha : 0 ≤ a) (ht : 0 ≤ cap) (hh : 0 ≤ h) (inside : cap ≤ a)
    (unit : a ^ 2 + b ^ 2 = 1) (boundary : cap ^ 2 + h ^ 2 = 1) : 0 ≤ a * h - b * cap := by
  have difference : (a * h) ^ 2 - (b * cap) ^ 2 = a ^ 2 - cap ^ 2 := calc
    (a * h) ^ 2 - (b * cap) ^ 2 = a ^ 2 * h ^ 2 - b ^ 2 * cap ^ 2 := by ring
    _ = a ^ 2 * (1 - cap ^ 2) - (1 - a ^ 2) * cap ^ 2 := by
      rw [show h ^ 2 = 1 - cap ^ 2 by linarith only [boundary],
        show b ^ 2 = 1 - a ^ 2 by linarith only [unit]]
    _ = a ^ 2 - cap ^ 2 := by ring
  have nonnegative := mul_nonneg (sub_nonneg.mpr inside) (add_nonneg ha ht)
  by_contra! negative
  have bcap : 0 < b * cap := by linarith only [negative, mul_nonneg ha hh]
  have prod := mul_neg_of_neg_of_pos negative (add_pos_of_nonneg_of_pos (mul_nonneg ha hh) bcap)
  nlinarith only [prod, difference, nonnegative]

/-- A gap from the circular cap optimum controls unused leakage budget. -/
theorem cap_gap_certificate (a b cap x y : ℝ)
    (b0 : 0 ≤ b) (cap0 : 0 ≤ cap) (inside : cap < a)
    (unit : a ^ 2 + b ^ 2 = 1) (feasible : Admissible cap x y) :
    (a * Real.sqrt (1 - cap ^ 2) - b * cap) * (cap - x) ≤
      Real.sqrt (1 - cap ^ 2) * (best a b cap - (a * x + b * y)) := by
  let h := Real.sqrt (1 - cap ^ 2)
  have ⟨height, boundary⟩ := capHeight a b cap unit cap0 inside
  have dot := unitDot cap h x y boundary feasible.2.2.2
  have nonnegative := mul_nonneg b0 (show 0 ≤ 1 - (cap * x + h * y) by linarith only [dot])
  have identity :
      h * ((a * cap + b * h) - (a * x + b * y)) =
        b * (1 - (cap * x + h * y)) + (a * h - b * cap) * (cap - x) := by
    calc
      _ = b * (cap ^ 2 + h ^ 2 - (cap * x + h * y)) +
          (a * h - b * cap) * (cap - x) := by ring
      _ = _ := by rw [boundary]
  rw [best, if_neg (not_le.mpr inside)]
  change (a * h - b * cap) * (cap - x) ≤ h * ((a * cap + b * h) - (a * x + b * y))
  linarith only [identity, nonnegative]

/-- Any unit-dose write respecting the cap is bounded by the piecewise frontier. -/
theorem upper_bound (a b cap x y : ℝ)
    (a0 : 0 ≤ a) (b0 : 0 ≤ b) (cap0 : 0 ≤ cap)
    (unit : a ^ 2 + b ^ 2 = 1) (feasible : Admissible cap x y) :
    a * x + b * y ≤ best a b cap := by
  by_cases free : a ≤ cap
  · rw [best, if_pos free]
    exact unitDot a b x y unit feasible.2.2.2
  · have inside := lt_of_not_ge free
    have ⟨height, boundary⟩ := capHeight a b cap unit cap0 inside
    have slope := favorableSlope a b cap (Real.sqrt (1 - cap ^ 2)) a0 cap0 height.le inside.le unit boundary
    have nonnegative := mul_nonneg slope (sub_nonneg.mpr feasible.2.2.1)
    have certified := le_trans nonnegative (cap_gap_certificate a b cap x y b0 cap0 inside unit feasible)
    have gain := nonneg_of_mul_nonneg_right certified height
    linarith only [gain]

/-- An explicit attainable point makes the unit-dose bound sharp. -/
theorem attained (a b cap : ℝ)
    (a0 : 0 ≤ a) (b0 : 0 ≤ b) (cap0 : 0 ≤ cap) (unit : a ^ 2 + b ^ 2 = 1) :
    ∃ x y, Admissible cap x y ∧ a * x + b * y = best a b cap := by
  by_cases free : a ≤ cap
  · refine ⟨a, b, ⟨a0, b0, free, unit.le⟩, ?_⟩
    rw [best, if_pos free]
    nlinarith only [unit]
  · have inside := lt_of_not_ge free
    have ⟨height, boundary⟩ := capHeight a b cap unit cap0 inside
    refine ⟨cap, Real.sqrt (1 - cap ^ 2), ⟨cap0, height.le, le_rfl, boundary.le⟩, ?_⟩
    simp only [best, if_neg free]

end NuisanceFrontier

#print axioms NuisanceFrontier.cap_gap_certificate
#print axioms NuisanceFrontier.upper_bound
#print axioms NuisanceFrontier.attained
