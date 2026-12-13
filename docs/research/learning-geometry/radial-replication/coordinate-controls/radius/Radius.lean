import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
namespace Radius
noncomputable section
open Finset
variable {ι : Type} (S : Finset ι) (u q d v : ι → ℝ) (c r : ℝ)
def dot (a b : ι → ℝ) := ∑ i ∈ S, a i * b i
def lin (a : ℝ) (x : ι → ℝ) (b : ℝ) (y : ι → ℝ) (i : ι) := a*x i + b*y i
def state := lin c u 1 q
def edit := lin 1 (state u q c) (-c) d
def isMatch := dot S u (edit u q d c) = dot S u (state u q c) ∧
  dot S (lin 1 (edit u q d c) (-1) (state u q c))
    (lin 1 (edit u q d c) (-1) (state u q c)) = c^2 ∧
  dot S (edit u q d c) (edit u q d c) = dot S q q

theorem commute : dot S u q = dot S q u := sum_congr rfl fun _ _ => mul_comm _ _
theorem left (a b : ℝ) : dot S (lin a u b q) d = a*dot S u d + b*dot S q d := by
  unfold dot lin
  rw [mul_sum,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring
theorem right (a b : ℝ) : dot S d (lin a u b q) = a*dot S d u + b*dot S d q := by
  rw [commute,left,commute S u d,commute S q d]

theorem obs :
    dot S u (edit u q d c) = dot S u (state u q c) - c*dot S u d ∧
    dot S (lin 1 (edit u q d c) (-1) (state u q c))
      (lin 1 (edit u q d c) (-1) (state u q c)) = c^2*dot S d d := by
  unfold edit
  simp only [left,right]
  constructor <;> ring

variable (hu : dot S u u = 1) (ho : dot S u q = 0)
include hu ho
theorem radius (hd : dot S d d = 1) (hud : dot S u d = 0) :
    dot S (edit u q d c) (edit u q d c) =
      dot S q q + 2*c*(c-dot S q d) := by
  unfold edit state
  simp only [left,right,commute S q u,commute S d u,commute S d q,hu,ho,hd,hud]
  ring

theorem sufficient (hd : dot S d d = 1) (hud : dot S u d = 0) (hqd : dot S q d = c) :
    isMatch S u q d c := by
  unfold isMatch
  rw [(obs S u q d c).1,(obs S u q d c).2,radius S u q d c hu ho hd hud,hqd,hd,hud]
  simp

theorem necessary (hc : c ≠ 0) (h : isMatch S u q d c) :
    dot S d d = 1 ∧ dot S u d = 0 ∧ dot S q d = c := by
  obtain ⟨ha,hb,he⟩ := h
  rw [(obs S u q d c).1] at ha
  rw [(obs S u q d c).2] at hb
  have hd : dot S d d = 1 := mul_left_cancel₀ (pow_ne_zero 2 hc) (by linarith)
  have hud : dot S u d = 0 := (mul_eq_zero.mp (show c*dot S u d=0 by linarith)).resolve_left hc
  rw [radius S u q d c hu ho hd hud] at he
  have hz : c-dot S q d = 0 :=
    (mul_eq_zero.mp (show c*(c-dot S q d)=0 by linarith)).resolve_left hc
  exact ⟨hd,hud,by linarith⟩

theorem impossible (hr : dot S q q = r^2) (hr0 : 0 ≤ r) (hc : c ≠ 0) (hlt : r < |c|) :
    ¬ isMatch S u q d c := by
  intro h
  obtain ⟨hd,_,hqd⟩ := necessary S u q d c hu ho hc h
  have hnn : 0 ≤ dot S (lin 1 q (-c) d) (lin 1 q (-c) d) :=
    sum_nonneg fun _ _ => mul_self_nonneg _
  simp only [left,right,commute S d q,hqd,hd,hr] at hnn
  nlinarith [sq_abs c, abs_nonneg c]

omit hu ho
def direction (sign : ℝ) :=
  lin (c/r^2) q (sign*Real.sqrt (1-c^2/r^2)) v

include hu ho
theorem construct (hr : dot S q q = r^2) (hr0 : 0 < r) (hcr : |c| ≤ r)
    (hv : dot S v v = 1) (huv : dot S u v = 0) (hqv : dot S q v = 0)
    (sign : ℝ) (hs : sign^2 = 1) :
    isMatch S u q (direction q v c r sign) c := by
  have hw : 0 ≤ 1-c^2/r^2 := by
    rw [sub_nonneg,div_le_iff₀ (sq_pos_of_pos hr0)]
    nlinarith [abs_nonneg c,sq_abs c]
  apply sufficient S u q _ c hu ho
  · unfold direction
    simp only [left,right,commute S v q,hqv,hr,hv]
    have hw2 := Real.sq_sqrt hw
    have eq : (sign*Real.sqrt (1-c^2/r^2))^2 = 1-c^2/r^2 := by rw [mul_pow,hs,hw2,one_mul]
    calc
      _ = (c/r^2)^2*r^2 + (sign*Real.sqrt (1-c^2/r^2))^2 := by ring
      _ = 1 := by rw [eq]; field_simp; ring
  · unfold direction
    rw [right,ho,huv]
    ring
  · unfold direction
    rw [right,hr,hqv]
    field_simp
    ring

theorem boundary (hc : c ≠ 0) (hr : dot S q q = c^2) :
    isMatch S u q (lin (1/c) q 0 u) c := by
  apply sufficient S u q _ c hu ho
  · simp only [left,right,hr,zero_mul,add_zero]
    field_simp
  · simp [right,ho]
  · simp only [right,hr,zero_mul,add_zero]
    field_simp

theorem original (hd : dot S d d = 1) (hud : dot S u d = 0) :
    (dot S (edit u q d c) (edit u q d c) +
      dot S (edit u q (lin (-1) d 0 q) c) (edit u q (lin (-1) d 0 q) c))/2 =
      dot S (state u q c) (state u q c) + c^2 := by
  unfold edit state
  simp only [left,right,commute S q u,commute S d u,commute S d q,hu,ho,hd,hud]
  ring

omit hu ho
theorem midpoint (i : ι) :
    (edit u q (direction q v c r 1) c i + edit u q (direction q v c r (-1)) c i)/2 =
      state u q c i - c^2/r^2*q i := by
  unfold edit direction lin
  ring

theorem collapse (hr : 0 < r) (he : r = |c|) :
    direction q v c r 1 = direction q v c r (-1) := by
  have h : c^2/r^2 = 1 := by
    rw [div_eq_iff (sq_pos_of_pos hr).ne',one_mul,he,sq_abs]
  simp [direction,h]

end
end Radius
#print axioms Radius.commute
#print axioms Radius.left
#print axioms Radius.right
#print axioms Radius.obs
#print axioms Radius.radius
#print axioms Radius.sufficient
#print axioms Radius.necessary
#print axioms Radius.impossible
#print axioms Radius.construct
#print axioms Radius.boundary
#print axioms Radius.original
#print axioms Radius.midpoint
#print axioms Radius.collapse
