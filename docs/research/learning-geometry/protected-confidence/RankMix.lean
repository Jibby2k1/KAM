import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace RankMix
noncomputable def mix (t p q : ℝ) := (1-t)*p+t*q

theorem gap (t a b u v : ℝ) :
    mix t a u - mix t b v = (a-b) - t*((a-b)-(u-v)) := by
  unfold mix
  ring

theorem order (t a b u v : ℝ) (h : 0 ≤ t) (k : t ≤ 1)
    (r : b ≤ a) (s : v ≤ u) : mix t b v ≤ mix t a u := by
  unfold mix
  nlinarith [mul_nonneg (sub_nonneg.mpr k) (sub_nonneg.mpr r),
    mul_nonneg h (sub_nonneg.mpr s)]

theorem threshold (t a b u v : ℝ) (h : b < a) (k : u ≤ v) :
    mix t b v < mix t a u ↔ t < (a-b)/((a-b)-(u-v)) := by
  rw [lt_div_iff₀ (show 0 < (a-b)-(u-v) by linarith)]
  constructor <;> intro h1 <;> linarith [gap t a b u v]

theorem strictMargin (a b u v r t : ℝ) (h : b < a) (k : u ≤ v)
    (hr : 0 < r) (ht : t = (1-r)*(a-b)/((a-b)-(u-v))) :
    mix t b v < mix t a u := by
  rw [threshold t a b u v h k, ht]
  exact (div_lt_div_iff_of_pos_right (by linarith : 0 < (a-b)-(u-v))).mpr
    (by nlinarith [mul_pos hr (sub_pos.mpr h)])

theorem brier (t a b y : ℝ) :
    (mix t a b - y)^2 = mix t ((a-y)^2) ((b-y)^2) - t*(1-t)*(a-b)^2 := by
  unfold mix
  ring
#print axioms gap
#print axioms order
#print axioms threshold
#print axioms strictMargin
#print axioms brier
end RankMix
