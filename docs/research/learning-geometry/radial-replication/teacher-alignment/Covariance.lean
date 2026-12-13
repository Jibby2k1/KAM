import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
One nonempty finite group of equally weighted positions. Scores are arbitrary
fixed real logits. The control may be any normalized row assignment. A common
control row need not be the mean teacher. No training dynamics assumed.
-/
namespace TeacherCov
noncomputable section
open Finset Real
variable {I J : Type} [Fintype I] [Nonempty I] [Fintype J] [Nonempty J]
structure Teacher (I J : Type) [Fintype J] where
  p : I → J → ℝ
  nonneg : ∀ i j, 0 ≤ p i j
  unit : ∀ i, ∑ j, p i j = 1

def avg (x : I → ℝ) := (∑ i, x i) / (Fintype.card I : ℝ)
def center (x : I → ℝ) (i : I) := x i - avg x
def cov (x y : I → ℝ) := ∑ i, center x i * center y i
def scoreCov (p z : I → J → ℝ) :=
  ∑ j, cov (fun i => p i j) (fun i => z i j)
def marginal (p z : I → J → ℝ) :=
  ∑ j, (∑ i, p i j) * avg (fun i => z i j)
def dot (p z : I → J → ℝ) := ∑ i, ∑ j, p i j * z i j

theorem centered (x : I → ℝ) : ∑ i, center x i = 0 := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  simp only [center, avg, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
  field_simp
  ring

theorem split (x y : I → ℝ) :
    ∑ i, x i * y i = cov x y + (∑ i, x i) * avg y := by
  have h : cov x y = ∑ i, x i * center y i := by
    unfold cov
    conv_lhs => enter [2, i, 1]; unfold center
    rw [show (∑ i, (x i - avg x) * center y i) =
      (∑ i, x i * center y i) - avg x * (∑ i, center y i) by
        simp only [sub_mul, sum_sub_distrib, mul_sum], centered, mul_zero, sub_zero]
  rw [h]
  simp only [center,mul_sub,sum_sub_distrib,← sum_mul,sub_add_cancel]

omit [Nonempty J] in
theorem dot_split (p z : I → J → ℝ) :
    dot p z = scoreCov p z + marginal p z := by
  unfold dot scoreCov marginal
  rw [sum_comm,← sum_add_distrib]
  exact sum_congr rfl fun j _ => split (fun i => p i j) (fun i => z i j)

variable (T U : Teacher I J) (z : I → J → ℝ)
def ce := ∑ i, ∑ j, T.p i j * (-log (exp (z i j) / ∑ k, exp (z i k)))
def gap := ce U z - ce T z

omit [Nonempty I] in
theorem partition : ce T z = (∑ i, log (∑ k, exp (z i k))) - dot T.p z := by
  unfold ce dot
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  have h : 0 < ∑ k, exp (z i k) := sum_pos (fun _ _ => exp_pos _) univ_nonempty
  calc
    _ = ∑ j, (T.p i j * log (∑ k, exp (z i k)) - T.p i j * z i j) := by
      refine sum_congr rfl fun j _ => ?_
      rw [log_div (exp_pos _).ne' h.ne', log_exp]
      ring
    _ = _ := by rw [sum_sub_distrib,← sum_mul,T.unit,one_mul]

omit [Nonempty I] in
theorem raw : gap T U z = dot T.p z - dot U.p z := by
  rw [gap,partition,partition]
  ring

theorem decompose : gap T U z =
    (scoreCov T.p z - scoreCov U.p z) + (marginal T.p z - marginal U.p z) := by
  rw [raw,dot_split,dot_split]
  ring

theorem balanced (h : ∀ j, ∑ i, U.p i j = ∑ i, T.p i j) :
    gap T U z = scoreCov T.p z - scoreCov U.p z := by
  rw [decompose]
  simp only [marginal,h,sub_self,add_zero]

theorem permuted (π : Equiv.Perm I) (h : ∀ i, U.p i = T.p (π i)) :
    gap T U z = scoreCov T.p z - scoreCov U.p z := by
  apply balanced
  intro j
  simp only [h]
  exact Equiv.sum_comp π (fun i => T.p i j)

theorem common (q : J → ℝ) (h : ∀ i, U.p i = q) :
    gap T U z = scoreCov T.p z + (marginal T.p z - marginal U.p z) := by
  have hu : scoreCov U.p z = 0 := by
    unfold scoreCov cov
    refine sum_eq_zero fun j _ => ?_
    simp only [h]
    change ∑ i, (q j - avg (fun _ : I => q j)) * center (fun i => z i j) i = 0
    rw [← mul_sum, centered, mul_zero]
  rw [decompose,hu,sub_zero]

theorem displacement (v : I → J → ℝ) (a : ℝ)
    (h : ∀ j, ∑ i, U.p i j = ∑ i, T.p i j) :
    gap T U (fun i j => z i j + a*v i j) - gap T U z =
      a * (scoreCov T.p v - scoreCov U.p v) := by
  rw [← balanced T U v h,raw,raw,raw]
  unfold dot
  simp only [mul_add, mul_sub, sum_add_distrib,mul_left_comm (T.p _ _) a,
    mul_left_comm (U.p _ _) a, ← mul_sum]
  ring

end
end TeacherCov
#print axioms TeacherCov.centered
#print axioms TeacherCov.split
#print axioms TeacherCov.dot_split
#print axioms TeacherCov.partition
#print axioms TeacherCov.raw
#print axioms TeacherCov.decompose
#print axioms TeacherCov.balanced
#print axioms TeacherCov.permuted
#print axioms TeacherCov.common
#print axioms TeacherCov.displacement
