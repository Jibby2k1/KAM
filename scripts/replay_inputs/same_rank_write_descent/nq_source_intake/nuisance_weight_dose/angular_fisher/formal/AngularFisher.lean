import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace AngularFisher

noncomputable def quadratic (a b c x y : ℝ) : ℝ :=
  a * x ^ 2 + 2 * b * x * y + c * y ^ 2

noncomputable def energy (a b c p q x y : ℝ) : ℝ :=
  quadratic a b c x y + 2 * p * x + 2 * q * y

/-- On the unit circle the finite gap equals the shifted quadratic plus stationarity error. -/
theorem exact_gap (a b c p q lam x y x0 y0 : ℝ)
    (unit : x ^ 2 + y ^ 2 = 1) (reference : x0 ^ 2 + y0 ^ 2 = 1) :
    energy a b c p q x y - energy a b c p q x0 y0 =
      quadratic (a + lam) b (c + lam) (x-x0) (y-y0) +
        2 * ((a+lam)*x0+b*y0+p) * (x-x0) +
        2 * (b*x0+(c+lam)*y0+q) * (y-y0) := by
  have norms : x ^ 2 + y ^ 2 - (x0 ^ 2 + y0 ^ 2) = 0 := by rw [unit, reference, sub_self]
  calc
    _ = quadratic (a + lam) b (c + lam) (x-x0) (y-y0) +
        2 * ((a+lam)*x0+b*y0+p) * (x-x0) +
        2 * (b*x0+(c+lam)*y0+q) * (y-y0) -
        lam * (x ^ 2 + y ^ 2 - (x0 ^ 2 + y0 ^ 2)) := by
      unfold energy quadratic
      ring
    _ = _ := by rw [norms, mul_zero, sub_zero]

/-- A stationary reference with a positive semidefinite shift globally minimizes the cost. -/
theorem globally_optimal (a b c p q lam x y x0 y0 : ℝ)
    (unit : x ^ 2 + y ^ 2 = 1) (reference : x0 ^ 2 + y0 ^ 2 = 1)
    (sx : (a+lam)*x0+b*y0+p = 0) (sy : b*x0+(c+lam)*y0+q = 0)
    (shiftPSD : ∀ dx dy, 0 ≤ quadratic (a+lam) b (c+lam) dx dy) :
    energy a b c p q x0 y0 ≤ energy a b c p q x y := by
  have gap := exact_gap a b c p q lam x y x0 y0 unit reference
  rw [sx, sy] at gap
  linarith only [gap, shiftPSD (x-x0) (y-y0)]

private theorem coordinate_bound (x y : ℝ) (unit : x ^ 2 + y ^ 2 = 1) : |x| ≤ 1 := by
  have square : x ^ 2 ≤ 1 := by linarith only [unit, sq_nonneg y]
  by_contra! large
  have prod := mul_pos (sub_pos.mpr large) (by linarith only [abs_nonneg x] : 0 < |x| + 1)
  have same := sq_abs x
  nlinarith only [prod, same, square]

/-- A numerical dual certificate bounds how far its reference can be from the global minimum. -/
theorem approximate_lower_bound (a b c p q lam x y x0 y0 eta : ℝ)
    (unit : x ^ 2 + y ^ 2 = 1) (reference : x0 ^ 2 + y0 ^ 2 = 1)
    (eta0 : 0 ≤ eta)
    (shiftLower : ∀ dx dy, -eta * (dx ^ 2 + dy ^ 2) ≤ quadratic (a+lam) b (c+lam) dx dy) :
    energy a b c p q x0 y0 -
      4 * (eta + |(a+lam)*x0+b*y0+p| + |b*x0+(c+lam)*y0+q|) ≤
        energy a b c p q x y := by
  have diffNorm : (x-x0)^2 + (y-y0)^2 ≤ 4 := by
    nlinarith only [unit, reference, sq_nonneg (x+x0), sq_nonneg (y+y0)]
  have normTerm := mul_le_mul_of_nonpos_left diffNorm (neg_nonpos.mpr eta0)
  have dx : |x-x0| ≤ 2 := by
    have s : |x-x0| ≤ |x|+|x0| := by simpa [sub_eq_add_neg] using abs_add_le x (-x0)
    linarith only [s, coordinate_bound x y unit, coordinate_bound x0 y0 reference]
  have dy : |y-y0| ≤ 2 := by
    have s : |y-y0| ≤ |y|+|y0| := by simpa [sub_eq_add_neg] using abs_add_le y (-y0)
    have yunit : y ^ 2 + x ^ 2 = 1 := by linarith only [unit]
    have yref : y0 ^ 2 + x0 ^ 2 = 1 := by linarith only [reference]
    linarith only [s, coordinate_bound y x yunit, coordinate_bound y0 x0 yref]
  let sx := (a+lam)*x0+b*y0+p
  let sy := b*x0+(c+lam)*y0+q
  have sxBound := (abs_le.mp (show |sx * (x-x0)| ≤ |sx| * 2 by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left dx (abs_nonneg sx))).1
  have syBound := (abs_le.mp (show |sy * (y-y0)| ≤ |sy| * 2 by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left dy (abs_nonneg sy))).1
  have gap := exact_gap a b c p q lam x y x0 y0 unit reference
  change _ = quadratic (a + lam) b (c + lam) (x-x0) (y-y0) + 2*sx*(x-x0) + 2*sy*(y-y0) at gap
  change energy a b c p q x0 y0 - 4 * (eta + |sx| + |sy|) ≤ _
  linarith only [normTerm, shiftLower (x-x0) (y-y0), sxBound, syBound, gap]

end AngularFisher

#print axioms AngularFisher.exact_gap
#print axioms AngularFisher.globally_optimal
#print axioms AngularFisher.approximate_lower_bound
