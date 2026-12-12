import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! A one-dimensional test of mixed probabilities on a fixed finite sample.
The projection equation is assumed, as it would be for exact normal equations. -/
namespace CueDirection
noncomputable section
open Finset
variable {I : Type*} [Fintype I]

def move (g t r : ℝ) := g + t * (g * (1-g)) * r
def mix (g p c : ℝ) := (1-g)*p + g*c
def signal (g p c r : ℝ) := r * (g*c / mix g p c - g)

theorem move_bounds {g t r : ℝ} (hg : 0 < g) (h : g < 1)
    (ht : |t| ≤ 1) (hr : |r| ≤ 1) :
    g^2 ≤ move g t r ∧ move g t r ≤ 1-(1-g)^2 := by
  have b : |t*r| ≤ 1 := by
    rw [abs_mul]
    exact (mul_le_mul ht hr (abs_nonneg _) zero_le_one).trans (one_mul _).le
  have w := (mul_pos hg (sub_pos.mpr h)).le
  unfold move
  constructor
  · linarith [mul_le_mul_of_nonneg_left (abs_le.mp b).1 w]
  · linarith [mul_le_mul_of_nonneg_left (abs_le.mp b).2 w]

theorem mix_ratio {g p c : ℝ} (t r : ℝ) (hq : 0 < mix g p c) :
    mix (move g t r) p c / mix g p c = 1 + t * signal g p c r := by
  unfold signal
  field_simp
  unfold mix move
  ring

theorem conserve (g r u : I → ℝ) (t : ℝ)
    (hortho : ∑ i, u i * (g i * (1-g i)) * r i = 0) :
    ∑ i, u i * move (g i) t (r i) = ∑ i, u i * g i := by
  calc
    _ = ∑ i, (u i * g i + t * (u i * (g i * (1-g i)) * r i)) := by
      apply sum_congr rfl
      intro i _
      unfold move
      ring
    _ = _ := by rw [sum_add_distrib, ← mul_sum, hortho, mul_zero, add_zero]

theorem tangent (a : I → ℝ) (t : ℝ) (h : ∀ i, 0 < 1 + t * a i) :
    ∑ i, Real.log (1 + t * a i) ≤ t * ∑ i, a i := by
  rw [mul_sum]
  apply sum_le_sum
  intro i _
  linarith [Real.log_le_sub_one_of_pos (h i)]

theorem opposite_sign_no_gain (a : I → ℝ) (t : ℝ) (h : ∀ i, 0 < 1 + t * a i)
    (hs : t * ∑ i, a i ≤ 0) : ∑ i, Real.log (1 + t * a i) ≤ 0 :=
  (tangent a t h).trans hs


theorem lower_bound {x : ℝ} (hx : -(1/3) ≤ x) :
    x - 3/2 * x^2 ≤ Real.log (1+x) := by
  have h : 0 < 1+x := by linarith
  have t := Real.log_le_sub_one_of_pos (inv_pos.mpr h)
  rw [Real.log_inv] at t
  have u : (1+x)⁻¹ ≤ 1-x+3/2*x^2 := by
    rw [inv_eq_one_div, div_le_iff₀ h]
    nlinarith [mul_nonneg (sq_nonneg x) (show 0 ≤ 1/3+x by linarith)]
  linarith

theorem constructive_step (a : I → ℝ) (ha : ∀ i, |a i| ≤ 1)
    (m : ℝ) (hm : ∑ i, a i = (Fintype.card I : ℝ) * m) (hb : |m| ≤ 1) :
    (Fintype.card I : ℝ) * m^2 / 6 ≤ ∑ i, Real.log (1 + (m/3) * a i) := by
  calc
    _ = ∑ i, ((m/3) * a i - m^2/6) := by
      rw [sum_sub_distrib, ← mul_sum, hm, sum_const, card_univ, nsmul_eq_mul]
      ring
    _ ≤ _ := by
      apply sum_le_sum
      intro i _
      have prod : |m*a i| ≤ 1 := by
        rw [abs_mul]
        exact (mul_le_mul hb (ha i) (abs_nonneg _) zero_le_one).trans (one_mul _).le
      have hg : -(1/3) ≤ (m/3)*a i := by linarith [(abs_le.mp prod).1]
      apply le_trans _ (lower_bound hg)
      have bound : 0 ≤ 1 - (a i)^2 := by
        obtain ⟨l,u⟩ := abs_le.mp (ha i)
        nlinarith [mul_nonneg (show 0 ≤ 1+a i by linarith) (sub_nonneg.mpr u)]
      nlinarith [mul_nonneg (sq_nonneg m) bound]

#print axioms move_bounds
#print axioms mix_ratio
#print axioms conserve
#print axioms tangent
#print axioms opposite_sign_no_gain
#print axioms lower_bound
#print axioms constructive_step
end
end CueDirection
