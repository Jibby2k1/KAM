import Mathlib.Data.Real.Basic
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/- Two-dimensional harmonic polynomials. The sine and cosine are represented by
   any unit pair. All expectation statements below are finite weighted averages. -/
namespace Orientation
noncomputable section

def A (x y : ℝ) := x*y
def B (x y : ℝ) := (x^2-y^2)/2
def U (c s x y : ℝ) := c*x+s*y
def V (c s x y : ℝ) := c*y-s*x
def C (c s : ℝ) := c^2-s^2
def S (c s : ℝ) := 2*c*s

theorem doubled_unit (c s : ℝ) (h : c^2+s^2=1) :
    C c s ^2 + S c s ^2 = 1 := by
  unfold C S
  calc
    _ = (c^2+s^2)^2 := by ring
    _ = 1 := by rw [h]; norm_num

theorem change_axes (c s x y : ℝ) :
    A (U c s x y) (V c s x y) = C c s * A x y - S c s * B x y ∧
    B (U c s x y) (V c s x y) = S c s * A x y + C c s * B x y := by
  unfold A B U V C S
  constructor <;> ring

theorem recover_product (c s x y : ℝ) (h : c^2+s^2=1) :
    C c s * A (U c s x y) (V c s x y) +
    S c s * B (U c s x y) (V c s x y) = A x y := by
  rw [(change_axes c s x y).1,(change_axes c s x y).2]
  linear_combination A x y * doubled_unit c s h

def re4 (x y : ℝ) := -(x^4-6*x^2*y^2+y^4)
def im4 (x y : ℝ) := 4*x*y*(x^2-y^2)

theorem harmonic_rotation (c s x y : ℝ) :
    re4 (U c s x y) (V c s x y) =
      C (C c s) (S c s) * re4 x y - S (C c s) (S c s) * im4 x y ∧
    im4 (U c s x y) (V c s x y) =
      S (C c s) (S c s) * re4 x y + C (C c s) (S c s) * im4 x y := by
  unfold U V re4 im4 C S
  constructor <;> ring

theorem harmonic_cancellation (c s x y : ℝ) :
    (re4 (U c s x y) (V c s x y)+re4 (U c s x (-y)) (V c s x (-y)))/2 =
      C (C c s) (S c s) * re4 x y ∧
    (im4 (U c s x y) (V c s x y)+im4 (U c s x (-y)) (V c s x (-y)))/2 =
      S (C c s) (S c s) * re4 x y := by
  rw [(harmonic_rotation c s x y).1,(harmonic_rotation c s x (-y)).1,
      (harmonic_rotation c s x y).2,(harmonic_rotation c s x (-y)).2]
  unfold im4 re4
  constructor <;> ring

theorem harmonic_strength :
    (6*(13/12)^2-2*(121/80) : ℝ) = 241/60 := by norm_num

def err (a b x y : ℝ) := a*A x y+b*B x y-A x y
def mse (a b x y : ℝ) := ((err a b x y)^2+(err a b x (-y))^2)/2

theorem phase_cost (a b x y : ℝ) :
    mse a b x y = (a-1)^2*(x*y)^2+b^2*(x^2-y^2)^2/4 := by
  unfold mse err A B
  ring

theorem stretch_cost (a b k x y : ℝ) (hk : k ≠ 0) :
    mse a b (k*x) (y/k) = (a-1)^2*(x*y)^2+b^2*(k^2*x^2-y^2/k^2)^2/4 := by
  rw [phase_cost]
  field_simp


theorem amplified (a b x y : ℝ) (hx : 1/4 ≤ x^2) (hy : y^2 ≤ 9/4) :
    (247/128)^2*b^2 ≤ mse a b (4*x) (y/4) := by
  rw [stretch_cost a b 4 x y (by norm_num)]
  have bound : (247/64 : ℝ) ≤ 4^2*x^2-y^2/4^2 := by linarith
  have hh := pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 247/64) bound 2
  nlinarith [mul_le_mul_of_nonneg_left hh (sq_nonneg b),sq_nonneg ((a-1)*(x*y))]

theorem line_mismatch (a b : ℝ) (h : a^2+b^2=1) :
    (C a b-1)^2+(S a b)^2=4*b^2 := by
  unfold C S
  linear_combination (a^2+b^2-1)*h


def harmonicError (a b d μ : ℝ) :=
  (d*C a b-μ)^2+(d*S a b)^2

theorem exact_error (a b d μ : ℝ) (h : a^2+b^2=1) :
    harmonicError a b d μ = (d-μ)^2+4*d*μ*b^2 := by
  unfold harmonicError C S
  linear_combination (d^2*(a^2+b^2+1)-2*d*μ)*h

theorem phase_bound (a b d μ : ℝ) (h : a^2+b^2=1)
    (hd : 0 ≤ d) (hm : 0 ≤ μ) :
    μ^2*b^2 ≤ harmonicError a b d μ := by
  rw [exact_error a b d μ h]
  have annealed :
      (d-μ)^2+4*d*μ*b^2-μ^2*b^2 = ((d-μ)*a)^2+(d^2+2*d*μ)*b^2 := by
    linear_combination -(d-μ)^2*h
  have nn := mul_nonneg (add_nonneg (sq_nonneg d)
    (mul_nonneg (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) hd) hm)) (sq_nonneg b)
  linarith [sq_nonneg ((d-μ)*a)]

theorem aligned_estimate_bound (a b k x y : ℝ) (h : a^2+b^2=1)
    (ha : 0 ≤ a) (hk : k ≠ 0) :
    mse a b (k*x) (y/k) ≤ b^2*((x*y)^2+(k^2*x^2-y^2/k^2)^2/4) := by
  rw [stretch_cost _ _ k x y hk]
  have ha' : a ≤ 1 := by nlinarith [sq_nonneg b]
  have t : (a-1)^2 ≤ b^2 := by nlinarith [mul_nonneg ha (sub_nonneg.mpr ha')]
  nlinarith [mul_le_mul_of_nonneg_right t (sq_nonneg (x*y))]

theorem norm_cannot_erase (b r : ℝ) (hb : b ≠ 0) (hr : r ≠ 0) :
    b/r ≠ 0 := div_ne_zero hb hr

theorem radial_loss (a b d r s : ℝ) :
    ((a+b*r^2-(r^2+d))^2+(a-b*r^2-(r^2+d))^2+
      (a+b*s^2-(s^2+d))^2+(a-b*s^2-(s^2+d))^2)/4 ≥
      (r^2-s^2)^2/4 := by
  nlinarith [sq_nonneg (2*(a-d)-r^2-s^2),sq_nonneg (b*r^2),sq_nonneg (b*s^2)]

#print axioms doubled_unit
#print axioms change_axes
#print axioms recover_product
#print axioms harmonic_rotation
#print axioms harmonic_cancellation
#print axioms harmonic_strength
#print axioms phase_cost
#print axioms stretch_cost
#print axioms amplified
#print axioms line_mismatch
#print axioms exact_error
#print axioms phase_bound
#print axioms aligned_estimate_bound
#print axioms norm_cannot_erase
#print axioms radial_loss
end
end Orientation
