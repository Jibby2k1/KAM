import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

noncomputable section
namespace Covariance
open Finset
variable {I J : Type*} [Fintype I] [Fintype J]

def avg (x : I → ℝ) := (Fintype.card I : ℝ)⁻¹ * ∑ i, x i
def cov (x h : I → ℝ) := avg fun i => (x i - avg x) * (h i - avg h)
def F (y q h : I → ℝ) := avg fun i => (y i - q i) * h i
def M (y q h : I → ℝ) := (avg y - avg q) * avg h
def U (y q h : I → ℝ) := M y q h - cov q h

theorem sub (x z : I → ℝ) : avg (fun i => x i - z i) = avg x - avg z := by
  simp only [avg, sum_sub_distrib, mul_sub]

theorem scale (x : I → ℝ) (b : ℝ) : avg (fun i => x i * b) = avg x * b := by
  simp only [avg, ← sum_mul, mul_assoc]

theorem commute (x : I → J → ℝ) :
    avg (fun i => avg (x i)) = avg (fun j => avg fun i => x i j) := by
  simp only [avg, ← mul_sum]
  rw [sum_comm]
  ring

theorem reindex (x : I → ℝ) (e : Equiv.Perm I) :
    avg (fun i => x (e i)) = avg x := by rw [avg, avg, Equiv.sum_comp]

variable [Nonempty I]

theorem constant (b : ℝ) : avg (fun _ : I => b) = b := by
  have n : (Fintype.card I : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_pos.ne'
  simp only [avg, sum_const, card_univ, nsmul_eq_mul, inv_mul_cancel_left₀ n]

theorem centered (x h : I → ℝ) :
    cov x h = avg (fun i => x i * h i) - avg x * avg h := by
  have l : avg (fun i => avg x * h i) = avg h * avg x := by
    simp_rw [mul_comm (avg x) (h _)]
    exact scale h (avg x)
  unfold cov
  simp only [sub_mul, mul_sub, sub, l, scale, constant (I := I)]
  ring

theorem bias (x : I → ℝ) : cov x (fun _ => 1) = 0 := by
  rw [centered, scale, constant, sub_self]

theorem full (y q h : I → ℝ) :
    F y q h = M y q h + cov y h - cov q h := by
  simp only [F, M, sub_mul, sub, centered]
  ring

theorem residual (y q h : I → ℝ) : F y q h = U y q h + cov y h := by
  rw [full, U]
  ring

theorem unpaired (y q h : I → ℝ) :
    F (fun _ => avg y) q h = M y q h - cov q h := by
  rw [full]
  simp only [M, centered, constant (I := I)]
  have l : avg (fun i => avg y * h i) = avg h * avg y := by
    simp_rw [mul_comm (avg y) (h _)]
    exact scale h (avg y)
  rw [l]
  ring

theorem balanced [Nonempty J] (y q h : I → ℝ) (r : J → I → I)
    (hr : ∀ i, avg (fun j => y (r j i)) = avg y) :
    avg (fun j => F (fun i => y (r j i)) q h) = U y q h := by
  unfold F
  rw [commute (fun j i => (y (r j i) - q i) * h i)]
  simp only [scale, sub, hr, constant (I := J)]
  exact unpaired y q h

omit [Nonempty I] in
theorem rotations [AddGroup I] (y q h : I → ℝ) :
    avg (fun k => F (fun i => y (i+k)) q h) = U y q h := by
  apply balanced y q h (fun k i => i+k)
  exact fun i => reindex y (Equiv.addLeft i)

theorem permutations [Fintype (Equiv.Perm I)] (y q h : I → ℝ) :
    avg (fun e : Equiv.Perm I => F (fun i => y (e i)) q h) = U y q h := by
  classical
  refine balanced y q h (fun (e : Equiv.Perm I) i => e i) ?_
  intro i
  have eq (j : I) : avg (fun e : Equiv.Perm I => y (e j)) =
      avg (fun e : Equiv.Perm I => y (e i)) := by
    have eq' := reindex (fun e : Equiv.Perm I => y (e i)) (Equiv.mulRight (Equiv.swap i j))
    simpa [Equiv.Perm.mul_apply] using eq'
  have hcomm := commute (fun (e : Equiv.Perm I) (j : I) => y (e j))
  simp only [reindex, constant] at hcomm
  rw [show (fun j => avg (fun e : Equiv.Perm I => y (e j))) = (fun _ : I => avg (fun e : Equiv.Perm I => y (e i))) from funext eq, constant] at hcomm
  exact hcomm.symm

end Covariance
end

#print axioms Covariance.sub
#print axioms Covariance.scale
#print axioms Covariance.commute
#print axioms Covariance.reindex
#print axioms Covariance.constant
#print axioms Covariance.centered
#print axioms Covariance.bias
#print axioms Covariance.full
#print axioms Covariance.residual
#print axioms Covariance.unpaired
#print axioms Covariance.balanced
#print axioms Covariance.rotations
#print axioms Covariance.permutations
