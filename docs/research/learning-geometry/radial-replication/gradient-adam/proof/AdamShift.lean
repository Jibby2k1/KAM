import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace AdamShift

-- alpha includes the first-moment bias correction. beta is the history weight.
-- The denominator supplied to V and W includes the second-moment correction and epsilon.
def V (alpha beta g d : ℝ) := alpha * (1-beta) * g / d
def W (alpha beta m w g d : ℝ) := alpha * (beta*m + (1-beta)*g) / d + w

theorem residual (alpha beta m w x y dx dy : ℝ) :
    W alpha beta m w x dx - W alpha beta m w y dy =
      (V alpha beta x dx - V alpha beta y dy) + alpha*beta*m*(dx⁻¹ - dy⁻¹) := by
  simp only [W, V, div_eq_mul_inv]
  ring

theorem decay_cancel (alpha beta m w x y dx dy : ℝ) :
    W alpha beta m w x dx - W alpha beta m w y dy =
      W alpha beta m 0 x dx - W alpha beta m 0 y dy := by
  rw [residual, residual]

theorem shared (alpha beta m w x y d : ℝ) :
    W alpha beta m w x d - W alpha beta m w y d =
      V alpha beta x d - V alpha beta y d := by
  rw [residual, sub_self, mul_zero, add_zero]

abbrev Vec (D : Type*) := D → ℝ
variable {D : Type*} [Fintype D]
def dot (x y : Vec D) : ℝ := ∑ i, x i * y i

theorem history_energy (a b z : Vec D) :
    dot (a+z-b) (a+z-b) - dot (a-b) (a-b) =
      2 * dot (a-b) z + dot z z := by
  simp only [dot, Finset.mul_sum, ← Finset.sum_sub_distrib,
    ← Finset.sum_add_distrib, Pi.add_apply, Pi.sub_apply]
  apply Finset.sum_congr rfl
  intros
  ring

theorem diff_sq (x y : Vec D) :
    dot (x-y) (x-y) = dot x x + dot y y - 2 * dot x y := by
  simp only [dot, Finset.mul_sum, ← Finset.sum_sub_distrib,
    ← Finset.sum_add_distrib, Pi.sub_apply]
  apply Finset.sum_congr rfl
  intros
  ring

def relativeSq (x y : Vec D) : ℝ :=
  2 * dot (x-y) (x-y) / (dot x x + dot y y)

theorem relative (x y : Vec D) (s t : ℝ) (hs : 0 < s) (ht : 0 < t)
    (hx : dot x x = s^2) (hy : dot y y = t^2) :
    relativeSq x y =
      2 * ((s/t - 1)^2 + 2 * (s/t) * (1 - dot x y / (s*t))) / ((s/t)^2 + 1) := by
  have hp : 0 < s^2 + t^2 := by nlinarith [sq_pos_of_pos hs]
  have hq : 0 < (s/t)^2 + 1 := by nlinarith [sq_nonneg (s/t)]
  rw [relativeSq, diff_sq, hx, hy]
  field_simp
  ring

-- Equal lengths within each pair allow cosine to use the common squared length directly.
def sameNormCos (x y : Vec D) := dot x y / dot x x

theorem orthogonal_history (x y h : Vec D) (s u : ℝ)
    (hs : 0 < s) (hu : 0 < u) (hx : dot x x = s) (hy : dot y y = s)
    (hh : dot h h = u) (hxy : dot x y = 0) (hxh : dot x h = 0) (hyh : dot y h = 0) :
    (x+h)-(y+h) = x-y ∧ dot (x+h) (x+h) = s+u ∧ dot (y+h) (y+h) = s+u ∧
      sameNormCos x y = 0 ∧ sameNormCos (x+h) (y+h) = u/(s+u) ∧
      0 < u/(s+u) ∧ relativeSq (x+h) (y+h) < relativeSq x y := by
  have expand (a b : Vec D) :
      dot (a+h) (b+h) = dot a b + dot a h + dot b h + dot h h := by
    simp only [dot, Pi.add_apply, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intros
    ring
  have xh : dot (x+h) (x+h) = s+u := by rw [expand, hx, hxh, hh]; ring
  have yh : dot (y+h) (y+h) = s+u := by rw [expand, hy, hyh, hh]; ring
  have cross : dot (x+h) (y+h) = u := by rw [expand, hxy, hxh, hyh, hh]; ring
  have diff : (x+h)-(y+h) = x-y := by simp
  refine ⟨diff, xh, yh, ?_, ?_, div_pos hu (add_pos hs hu), ?_⟩
  · rw [sameNormCos, hxy, zero_div]
  · rw [sameNormCos, xh, cross]
  · rw [relativeSq, relativeSq, diff, diff_sq, hx, hy, hxy, xh, yh]
    rw [div_lt_div_iff₀ (by linarith : 0 < s+u+(s+u)) (by linarith : 0 < s+s)]
    nlinarith [mul_pos hs hu]

#print axioms residual
#print axioms decay_cancel
#print axioms shared
#print axioms history_energy
#print axioms diff_sq
#print axioms relative
#print axioms orthogonal_history
end AdamShift
