import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/- Four signs have equal probability. The third input stays fixed.
   No assumptions on the source of the scores. -/
namespace RectangleRisk
noncomputable section
def A (x : ℝ) := Real.log (1 + Real.exp x)
def prob (x : ℝ) := Real.exp x / (1 + Real.exp x)
def loss (p q : ℝ) := A q - p*q
def gap (x y : ℝ) := A y - A x - prob x * (y-x)

theorem normalizer (x : ℝ) : Real.exp (A x) = 1 + Real.exp x :=
  Real.exp_log (by linarith [Real.exp_pos x])

theorem zero (x : ℝ) : gap x x = 0 := by unfold gap; ring

theorem nonnegative (x y : ℝ) : 0 ≤ gap x y := by
  let d := A x - A y
  have h : Real.exp d + Real.exp x * Real.exp (y-x+d) = 1+Real.exp x := by
    rw [← Real.exp_add, show x + (y - x + d) = y + d by ring, Real.exp_add,
        ← one_add_mul]
    unfold d
    rw [Real.exp_sub, normalizer, normalizer]
    have hy : 0 < 1 + Real.exp y := by linarith [Real.exp_pos y]
    field_simp
  have h1 := Real.add_one_le_exp d
  have h2 := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (y-x+d)) (Real.exp_pos x).le
  have hx : 0 < 1 + Real.exp x := by linarith [Real.exp_pos x]
  unfold gap prob
  rw [sub_nonneg, div_mul_eq_mul_div, div_le_iff₀ hx]
  unfold d at h h1 h2
  linarith only [h,h1,h2]

def mixed (a b c d : ℝ) := (a-b-c+d)/4
def risk (p n a b c d : ℝ) := (loss p a + loss n b + loss n c + loss p d)/4
def remCost (x y a b c d : ℝ) := (gap x a + gap y b + gap y c + gap x d)/4

theorem corner (x y : ℝ) : mixed x y y x = (x-y)/2 := by unfold mixed; ring

theorem rem_nonnegative (x y a b c d : ℝ) : 0 ≤ remCost x y a b c d := by
  unfold remCost
  linarith [nonnegative x a, nonnegative y b, nonnegative y c, nonnegative x d]

theorem split (p n x y a b c d : ℝ)
    (mass : prob x + prob y = p+n) :
    risk p n a b c d - risk p n x y y x =
      remCost x y a b c d + (prob x - p)*(mixed a b c d - (x-y)/2) := by
  unfold risk loss remCost gap mixed
  rw [show prob y = p+n-prob x by linarith only [mass]]
  ring

theorem fixed_coefficient (p n x y a b c d : ℝ)
    (mass : prob x + prob y = p+n) (same : mixed a b c d = (x-y)/2) :
    risk p n a b c d - risk p n x y y x = remCost x y a b c d := by
  rw [split p n x y a b c d mass, same, sub_self, mul_zero, add_zero]

theorem floor_at_cap (p n x y a b c d : ℝ)
    (mass : prob x + prob y = p+n) (limited : mixed a b c d ≤ (x-y)/2)
    (ordered : prob x ≤ p) :
    risk p n x y y x ≤ risk p n a b c d := by
  have h := mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr ordered) (sub_nonpos.mpr limited)
  linarith only [split p n x y a b c d mass, rem_nonnegative x y a b c d,h]

theorem interval_cost (p n a b c d : ℝ) (limited : mixed a b c d ≤ 0) (ord : n ≤ p)
    (x : ℝ) (mean : 2*prob x = p+n) :
    risk p n x x x x ≤ risk p n a b c d := by
  exact floor_at_cap p n x x a b c d (by linarith) (by linarith) (by linarith)

theorem affine (u v w : ℝ) :
    mixed (u+v+w) (u+v-w) (u-v+w) (u-v-w) = 0 := by unfold mixed; ring

theorem row_bound (a b c d D : ℝ)
    (h : a - b ≤ 2*D) (k : d - c ≤ 2*D) : mixed a b c d ≤ D := by
  unfold mixed
  linarith

theorem feature_cap (a b c d U V : ℝ)
    (row₁ : |a - b| ≤ 2*V) (row₂ : |d - c| ≤ 2*V)
    (col₁ : |a - c| ≤ 2*U) (col₂ : |d - b| ≤ 2*U) :
    |mixed a b c d| ≤ min U V := by
  rw [abs_le] at row₁ row₂ col₁ col₂
  unfold mixed
  apply le_min <;> rw [abs_le] <;> constructor <;> linarith

open Finset
variable {I : Type*} [Fintype I]

theorem additive_cap (a b c d v B : I → ℝ) (h : ∀ i, |mixed (a i) (b i) (c i) (d i)| ≤ B i)
    (j k l m : ℝ) (cancel : mixed j k l m = 0) :
    mixed (j + ∑ i, v i*a i) (k + ∑ i, v i*b i)
      (l + ∑ i, v i*c i) (m + ∑ i, v i*d i) ≤ ∑ i, |v i| * B i := by
  have step : (∑ i, v i * mixed (a i) (b i) (c i) (d i)) ≤ ∑ i, |v i| * B i := by
    apply sum_le_sum
    intro i _
    apply le_trans (le_abs_self _)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (h i) (abs_nonneg _)
  unfold mixed at *
  simp only [← mul_div_assoc, mul_add, mul_sub] at step
  simp only [div_eq_mul_inv, ← sum_mul, sum_add_distrib, sum_sub_distrib] at step
  linarith

theorem sharp (p n x y : ℝ) (mass : prob x + prob y = p+n)
    (ordered : prob x ≤ p) :
    IsLeast {z : ℝ | ∃ a b c d : ℝ, mixed a b c d ≤ (x-y)/2 ∧ z = risk p n a b c d}
      (risk p n x y y x) := by
  constructor
  · exact ⟨x, y, y, x, (corner x y).le, rfl⟩
  · rintro _ ⟨a,b,c,d,h,rfl⟩
    exact floor_at_cap p n x y a b c d mass h ordered

end
end RectangleRisk
#print axioms RectangleRisk.normalizer
#print axioms RectangleRisk.zero
#print axioms RectangleRisk.nonnegative
#print axioms RectangleRisk.corner
#print axioms RectangleRisk.rem_nonnegative
#print axioms RectangleRisk.split
#print axioms RectangleRisk.fixed_coefficient
#print axioms RectangleRisk.floor_at_cap
#print axioms RectangleRisk.interval_cost
#print axioms RectangleRisk.affine
#print axioms RectangleRisk.row_bound
#print axioms RectangleRisk.feature_cap
#print axioms RectangleRisk.additive_cap
#print axioms RectangleRisk.sharp
