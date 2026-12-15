import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
open Finset
namespace Projection
variable {E : Type} [Fintype E]
def dp (u v : E → ℝ) := ∑ i, u i * v i

theorem axes (u v : E → ℝ) (h : dp u u = dp v v) :
    dp (fun i => u i+v i) (fun i => u i-v i) = 0 := by
  have e : ∀ i, (u i+v i)*(u i-v i) = u i*u i-v i*v i := by intro i; ring
  unfold dp at *
  simp_rw [e]
  rw [sum_sub_distrib,h,sub_self]

theorem fixed (a x b : E → ℝ) (hb : dp x b = 0) :
    dp (fun i => a i+x i) b = dp a b := by
  unfold dp at *
  simp_rw [add_mul]
  rw [sum_add_distrib,hb,add_zero]

theorem cs (x y : E → ℝ) : dp x y ^ 2 ≤ dp x x * dp y y := by
  have h : 0 ≤ ∑ i, ∑ j, (x i*y j-x j*y i)^2 :=
    sum_nonneg fun i _ => sum_nonneg fun j _ => sq_nonneg _
  have e : ∀ i j, (x i*y j-x j*y i)^2 =
      x i*x i*(y j*y j)+y i*y i*(x j*x j)-2*(x i*y i)*(x j*y j) := by
    intro i j
    ring
  simp_rw [e,sum_sub_distrib,sum_add_distrib,← mul_sum,← sum_mul,← mul_sum] at h
  unfold dp
  linarith

theorem omitted (a b x y : E → ℝ) (ha : dp a y = 0) (hb : dp x b = 0) :
    (dp (fun i => a i+x i) (fun i => b i+y i) - dp a b)^2 ≤ dp x x * dp y y := by
  have h := cs x y
  unfold dp at *
  simp_rw [add_mul,mul_add,sum_add_distrib]
  rw [ha,hb]
  convert h using 1
  ring
end Projection
#print axioms Projection.axes
#print axioms Projection.fixed
#print axioms Projection.cs
#print axioms Projection.omitted
