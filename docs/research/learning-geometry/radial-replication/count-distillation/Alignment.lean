import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
/-!
Fixed logits and equal row weights. The loss contrast is permuted-teacher
cross-entropy minus true-teacher cross-entropy, so a positive value favors
the true assignment. Losses here are sums. Divide by the same positive row
count for means. A permutation within groups preserves all group-only
logit terms. The result does not compare separately trained models.
-/
namespace Alignment
noncomputable section
open Real Finset
variable {I J K : Type} [Fintype I] [Fintype J] [Nonempty J]
structure Teacher (I J : Type) [Fintype J] where
  p : I → J → ℝ
  nonneg : ∀ i j, 0 ≤ p i j
  unit : ∀ i, ∑ j, p i j = 1

variable (T : Teacher I J) (z : I → J → ℝ) (π : Equiv.Perm I)
def Z (i : I) := ∑ j, exp (z i j)
def row (i k : I) := ∑ j, T.p k j * (-log (exp (z i j)/ Z z i))
def contrast := ∑ i, (row T z i (π i) - row T z i i)
def alignment := ∑ i, ∑ j, (T.p i j - T.p (π i) j)*z i j

omit [Fintype I] in
theorem partition (i k : I) :
    row T z i k = log (Z z i) - ∑ j, T.p k j*z i j := by
  have hz : 0 < Z z i := sum_pos (fun j _ => exp_pos _) univ_nonempty
  calc
    _ = ∑ j, (T.p k j * log (Z z i) - T.p k j * z i j) := by
      refine sum_congr rfl fun j _ => ?_
      rw [log_div (exp_pos _).ne' hz.ne',log_exp]
      ring
    _ = _ := by rw [sum_sub_distrib,← sum_mul,T.unit,one_mul]

omit [Fintype I] in
theorem cancel (i k : I) :
    row T z i k - row T z i i = ∑ j, (T.p i j - T.p k j)*z i j := by
  rw [partition,partition]
  simp only [sub_mul,sum_sub_distrib]
  ring

theorem identity : contrast T z π = alignment T z π :=
  sum_congr rfl fun i _ => cancel T z i (π i)

theorem invariant (h : ∀ i, z (π i) = z i) : contrast T z π = 0 := by
  rw [identity]
  unfold alignment
  simp only [sub_mul,sum_sub_distrib]
  have hp := Equiv.sum_comp π (fun i => ∑ j, T.p i j*z i j)
  simp only [h] at hp
  exact sub_eq_zero.mpr hp.symm

theorem group_only (group : I → K) (h : ∀ i, group (π i) = group i)
    (scores : K → J → ℝ) :
    contrast T (fun i => scores (group i)) π = 0 :=
  invariant T _ π fun i => congrArg scores (h i)

theorem residual (group : I → K) (h : ∀ i, group (π i) = group i)
    (scores : K → J → ℝ) (offset : I → ℝ) :
    contrast T z π =
      ∑ i, ∑ j, (T.p i j - T.p (π i) j) * (z i j - scores (group i) j - offset i) := by
  have zero := group_only T π group h scores
  rw [identity] at zero
  rw [identity]
  calc
    _ = alignment T z π - alignment T (fun i => scores (group i)) π := by rw [zero, sub_zero]
    _ = _ := by
      unfold alignment
      rw [← sum_sub_distrib]
      refine sum_congr rfl fun i _ => ?_
      have hn : ∑ j, (T.p i j - T.p (π i) j)*offset i = 0 := by
        rw [← sum_mul,sum_sub_distrib,T.unit,T.unit,sub_self,zero_mul]
      simp only [mul_sub,sum_sub_distrib,hn,sub_zero]

end
end Alignment
#print axioms Alignment.partition
#print axioms Alignment.cancel
#print axioms Alignment.identity
#print axioms Alignment.invariant
#print axioms Alignment.group_only
#print axioms Alignment.residual
