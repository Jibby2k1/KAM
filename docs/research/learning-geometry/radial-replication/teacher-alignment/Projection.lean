import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
At common logits, the cross-entropy contrast is linear in the logits. Its
coefficient vector is the gradient difference. We give its exact finite
increment, then project the coefficient onto the centered target axis.
All statements are in logit space with equal Euclidean coordinate weights.
-/
namespace TargetAxis
noncomputable section
open Finset Real

variable {J : Type} [Fintype J]
def ce (p z : J → ℝ) := ∑ j, p j * (-log (exp (z j) / ∑ k, exp (z k)))
def dot (x y : J → ℝ) := ∑ j, x j * y j
def energy (x : J → ℝ) := dot x x
def gradGap (A B : J → ℝ) (j : J) := B j - A j

theorem partition [Nonempty J] (p z : J → ℝ) (h : ∑ j, p j = 1) :
    ce p z = log (∑ k, exp (z k)) - dot p z := by
  have hz : 0 < ∑ k, exp (z k) := sum_pos (fun _ _ => exp_pos _) univ_nonempty
  calc
    _ = ∑ j, (p j * log (∑ k, exp (z k)) - p j * z j) := by
      refine sum_congr rfl fun j _ => ?_
      rw [log_div (exp_pos _).ne' hz.ne', log_exp]
      ring
    _ = _ := by rw [sum_sub_distrib,← sum_mul,h,one_mul]; rfl

variable (A B : J → ℝ) (hA : ∑ j, A j = 1) (hB : ∑ j, B j = 1)
include hA hB in
theorem contrast [Nonempty J] (z : J → ℝ) :
    ce A z - ce B z = dot (gradGap A B) z := by
  rw [partition A z hA,partition B z hB]
  simp only [dot,gradGap,sub_mul,sum_sub_distrib]
  ring

include hA hB in
theorem increment [Nonempty J] (z v : J → ℝ) :
    let f := fun x => ce A x - ce B x
    f (fun j => z j + v j) - f z = dot (gradGap A B) v := by
  dsimp only
  rw [contrast A B hA hB, contrast A B hA hB]
  simp only [dot,mul_add,sum_add_distrib,add_sub_cancel_left]

include hA hB in
theorem zero_mass : ∑ j, gradGap A B j = 0 := by
  simp only [gradGap,sum_sub_distrib,hA,hB,sub_self]

variable [DecidableEq J] (y : J) (g : J → ℝ)
def size (J : Type) [Fintype J] := (Fintype.card J : ℝ)
def axis (j : J) := (if j = y then (1:ℝ) else 0) - 1 / size J
def component (j : J) := (size J / (size J - 1) * g y) * axis y j
def residual (j : J) := g j - component y g j

theorem pairing (h : ∑ j, g j = 0) : dot (axis y) g = g y := by
  simp only [dot,axis,sub_mul,sum_sub_distrib,← mul_sum,h,mul_zero,sub_zero]
  simp

variable (hn : 1 < size J)
include hn in
theorem axis_sum : ∑ j, axis y j = 0 := by
  have hn0 : size J ≠ 0 := (zero_lt_one.trans hn).ne'
  simp only [axis,sum_sub_distrib,sum_const,card_univ,nsmul_eq_mul]
  rw [sum_ite_eq' univ y, if_pos (mem_univ _)]
  change 1 - size J * (1 / size J) = 0
  field_simp
  ring

include hn in
theorem target : component y g y = g y := by
  have hn0 : size J ≠ 0 := (zero_lt_one.trans hn).ne'
  have hn1 : size J - 1 ≠ 0 := (sub_pos.mpr hn).ne'
  simp only [component,axis,if_true]
  field_simp

include hn in
theorem target_zero : residual y g y = 0 := by
  rw [residual,target y g hn,sub_self]

include hn in
theorem residual_sum (h : ∑ j, g j = 0) : ∑ j, residual y g j = 0 := by
  simp only [residual,component,sum_sub_distrib,← mul_sum,h,axis_sum y hn,mul_zero,sub_zero]

include hn in
theorem alternatives (h : ∑ j, g j = 0) :
    ∑ j ∈ univ.erase y, residual y g j = 0 := by
  rw [sum_erase_eq_sub (mem_univ _),residual_sum y g hn h,target_zero y g hn,sub_zero]

include hn in
theorem orthogonal (h : ∑ j, g j = 0) :
    dot (axis y) (residual y g) = 0 := by
  rw [pairing y _ (residual_sum y g hn h),target_zero y g hn]

include hn in
theorem orthogonal_component (h : ∑ j, g j = 0) :
    dot (component y g) (residual y g) = 0 := by
  have hz := orthogonal y g hn h
  unfold dot at *
  simp only [component,mul_assoc,← mul_sum,hz,mul_zero]

include hn in
theorem projected_energy :
    energy (component y g) = size J / (size J - 1) * (g y)^2 := by
  have h : ∑ j, component y g j = 0 := by
    simp only [component,← mul_sum,axis_sum y hn,mul_zero]
  calc
    _ = size J / (size J - 1) * g y * dot (axis y) (component y g) := by
      unfold energy dot
      rw [mul_sum]
      exact sum_congr rfl fun j _ => mul_assoc _ _ _
    _ = _ := by rw [pairing y _ h,target y g hn]; ring

include hn in
theorem split_energy (h : ∑ j, g j = 0) :
    energy g = size J / (size J - 1) * (g y)^2 + energy (residual y g) := by
  rw [← projected_energy y g hn]
  calc
    _ = energy (component y g) + energy (residual y g) +
        2 * dot (component y g) (residual y g) := by
      unfold energy dot
      rw [mul_sum,← sum_add_distrib,← sum_add_distrib]
      refine sum_congr rfl fun j _ => ?_
      unfold residual
      ring
    _ = _ := by rw [orthogonal_component y g hn h,mul_zero,add_zero]

include hA hB hn in
theorem gradient_energy :
    energy (gradGap A B) = size J / (size J - 1) * (B y - A y)^2 +
      energy (residual y (gradGap A B)) :=
  split_energy y _ hn (zero_mass A B hA hB)

end
end TargetAxis
#print axioms TargetAxis.partition
#print axioms TargetAxis.contrast
#print axioms TargetAxis.increment
#print axioms TargetAxis.zero_mass
#print axioms TargetAxis.pairing
#print axioms TargetAxis.axis_sum
#print axioms TargetAxis.target
#print axioms TargetAxis.target_zero
#print axioms TargetAxis.residual_sum
#print axioms TargetAxis.alternatives
#print axioms TargetAxis.orthogonal
#print axioms TargetAxis.orthogonal_component
#print axioms TargetAxis.projected_energy
#print axioms TargetAxis.split_energy
#print axioms TargetAxis.gradient_energy
