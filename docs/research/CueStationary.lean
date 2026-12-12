import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The interpolation share t lies in the second half of a probability segment.
Use the centered coordinate z = 2t - 1. All slopes are with respect to t.
Stationarity is an assumption. This file only brackets such a stationary point.
-/
namespace CueStationary
noncomputable section
open Finset

def share (z : ℝ) := (1+z)/2
def row (r z : ℝ) := 2*r/(1+z*r)

variable {r z : ℝ}

theorem coordinate_change {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (z : ℝ) :
    (1-share z)*a + share z*b = (a+b)/2 * (1 + z*((b-a)/(a+b))) := by
  have hp := add_pos ha hb
  unfold share
  field_simp
  ring

theorem denominator (hr : |r| < 1) (hz : 0 ≤ z) :
    1-z ≤ 1+z*r ∧ 1+z*r ≤ 1+z := by
  obtain ⟨lo,hi⟩ := abs_lt.mp hr
  constructor
  · linarith [mul_le_mul_of_nonneg_left lo.le hz]
  · linarith [mul_le_mul_of_nonneg_left hi.le hz]

theorem row_bounds (hr : |r| < 1) (hz : 0 ≤ z) (hu : z < 1) :
    (1-z)*(2*r-row r z) ≤ 2*z*r^2 ∧ 2*z*r^2 ≤ (1+z)*(2*r-row r z) := by
  obtain ⟨a,b⟩ := denominator hr hz
  have hp := lt_of_lt_of_le (sub_pos.mpr hu) a
  have eq : 2*r-row r z = 2*z*r^2/(1+z*r) := by
    unfold row
    rw [eq_div_iff hp.ne', sub_mul, div_mul_cancel₀ _ hp.ne']
    ring
  rw [eq]
  have hn : 0 ≤ 2*z*r^2/(1+z*r) := div_nonneg (mul_nonneg (mul_nonneg (by norm_num) hz) (sq_nonneg r)) hp.le
  constructor
  · exact (mul_le_mul_of_nonneg_right a hn).trans_eq (mul_div_cancel₀ _ hp.ne')
  · exact (mul_div_cancel₀ _ hp.ne').symm.trans_le (mul_le_mul_of_nonneg_right b hn)

variable {I : Type*} [Fintype I]

structure Weights (w : I → ℝ) : Prop where
  nonneg : ∀ i, 0 ≤ w i
  mass : ∑ i, w i = 1

def midpoint (w R : I → ℝ) := ∑ i, w i * (2*R i)
def slope (w R : I → ℝ) (z : ℝ) := ∑ i, w i * row (R i) z
def second (w R : I → ℝ) := ∑ i, w i * (R i)^2

variable {w R : I → ℝ} {lo hi L B : ℝ}

theorem midpoint_value (w R : I → ℝ) : slope w R 0 = midpoint w R := by
  simp [slope, midpoint, row]

theorem weighted_bounds (hw : Weights w) (hr : ∀ i, |R i| < 1)
    (hz : 0 ≤ z) (hu : z < 1) :
    (1-z)*(midpoint w R - slope w R z) ≤ 2*z*second w R ∧
    2*z*second w R ≤ (1+z)*(midpoint w R - slope w R z) := by
  unfold midpoint slope second
  rw [← sum_sub_distrib, mul_sum, mul_sum, mul_sum]
  constructor
  · apply sum_le_sum
    intro i _
    rw [← mul_sub, mul_left_comm (1-z), mul_left_comm (2*z)]
    exact mul_le_mul_of_nonneg_left (row_bounds (hr i) hz hu).1 (hw.nonneg i)
  · apply sum_le_sum
    intro i _
    rw [← mul_sub, mul_left_comm (1+z), mul_left_comm (2*z)]
    exact mul_le_mul_of_nonneg_left (row_bounds (hr i) hz hu).2 (hw.nonneg i)

theorem locate (hw : Weights w) (hr : ∀ i, |R i| < 1)
    (hm : lo ≤ midpoint w R ∧ midpoint w R ≤ hi)
    (hm2 : L ≤ second w R ∧ second w R ≤ B)
    (hlo : 0 < lo) (gap : hi < 2*L)
    (hz : 0 ≤ z) (hu : z < 1) (stationary : slope w R z = 0) :
    lo/(2*B+lo) ≤ z ∧ z ≤ hi/(2*L-hi) := by
  have h := weighted_bounds hw hr hz hu
  rw [stationary, sub_zero] at h
  have h2 : 0 ≤ 2*z := mul_nonneg (by norm_num) hz
  have hb : 0 ≤ B := (sum_nonneg (s := univ)
      (fun i _ => mul_nonneg (hw.nonneg i) (sq_nonneg (R i)))).trans hm2.2
  constructor
  · apply (div_le_iff₀ (show 0 < 2*B+lo by linarith)).mpr
    have a := mul_le_mul_of_nonneg_left hm.1 (sub_nonneg.mpr hu.le)
    have b := mul_le_mul_of_nonneg_left hm2.2 h2
    linarith [a.trans (h.1.trans b)]
  · apply (le_div_iff₀ (sub_pos.mpr gap)).mpr
    have a := mul_le_mul_of_nonneg_left hm2.1 h2
    have b := mul_le_mul_of_nonneg_left hm.2 (add_nonneg zero_le_one hz)
    linarith [a.trans (h.2.trans b)]

theorem share_bounds (hw : Weights w) (hr : ∀ i, |R i| < 1)
    (hm : lo ≤ midpoint w R ∧ midpoint w R ≤ hi)
    (hm2 : L ≤ second w R ∧ second w R ≤ B)
    (hlo : 0 < lo) (gap : hi < 2*L)
    (hz : 0 ≤ z) (hu : z < 1) (stationary : slope w R z = 0) :
    (1 + lo/(2*B+lo))/2 ≤ share z ∧ share z ≤ (1 + hi/(2*L-hi))/2 := by
  obtain ⟨a,b⟩ := locate hw hr hm hm2 hlo gap hz hu stationary
  unfold share
  constructor <;> linarith

/-- Tangency of the exponential at the weighted mean log complement. -/
theorem jensen_row (hr : |r| < 1) (m : ℝ) :
    Real.exp m * (Real.log (1-r^2) - m + 1) ≤ 1-r^2 := by
  have hp : 0 < 1-r^2 := by
    obtain ⟨a,b⟩ := abs_lt.mp hr
    rw [show 1-r^2=(1+r)*(1-r) by ring]
    exact mul_pos (by linarith) (sub_pos.mpr b)
  have h := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (Real.log (1-r^2) - m))
    (Real.exp_pos m).le
  rw [← Real.exp_add, add_sub_cancel, Real.exp_log hp] at h
  exact h

/-- Jensen gives a tighter upper bound on the second moment than 2J. -/
theorem jensen_bound {J : ℝ} (hw : Weights w) (hr : ∀ i, |R i| < 1)
    (hj : J = -(∑ i, w i * Real.log (1-(R i)^2))/2) :
    second w R ≤ 1 - Real.exp (-2*J) ∧ 1 - Real.exp (-2*J) ≤ 2*J := by
  let m := -2*J
  have eq : ∑ i, w i * Real.log (1-(R i)^2) = m := by unfold m; linarith
  have h := sum_le_sum (s := univ) (fun i _ =>
    mul_le_mul_of_nonneg_left (jensen_row (hr i) m) (hw.nonneg i))
  simp only [mul_left_comm (w _) (Real.exp m), ← mul_sum, mul_add (w _), mul_sub (w _),
    mul_one, sum_add_distrib, sum_sub_distrib, ← sum_mul, eq, hw.mass, one_mul,
    sub_self, zero_add] at h
  constructor
  · change second w R ≤ 1 - Real.exp m
    unfold second
    linarith
  · linarith [Real.add_one_le_exp (-2*J)]

#print axioms coordinate_change
#print axioms denominator
#print axioms row_bounds
#print axioms midpoint_value
#print axioms weighted_bounds
#print axioms locate
#print axioms share_bounds
#print axioms jensen_row
#print axioms jensen_bound
end
end CueStationary
