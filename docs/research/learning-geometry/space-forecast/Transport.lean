import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
namespace Transport
noncomputable section
open Real
variable {I J : Type} [Fintype I] [Fintype J]
def ce (w p : J → ℝ) : ℝ := ∑ j, -(w j * log (p j))
def kl (w p : J → ℝ) : ℝ := ce w p - ce w w
def mix (a : I → ℝ) (w : I → J → ℝ) (j : J) := ∑ i, a i * w i j
def info (a : I → ℝ) (w : I → J → ℝ) :=
  ∑ i, a i * kl (w i) (mix a w)
theorem shared (a : I → ℝ) (w : I → J → ℝ) (q : J → ℝ) :
    ce (mix a w) q = ∑ i, a i * ce (w i) q := by
  unfold ce mix
  simp_rw [Finset.sum_mul, ← Finset.sum_neg_distrib, Finset.mul_sum, mul_neg, mul_assoc]
  exact Finset.sum_comm
theorem chain (a : I → ℝ) (w : I → J → ℝ) :
    info a w = ce (mix a w) (mix a w) - ∑ i, a i * ce (w i) (w i) := by
  unfold info kl
  simp_rw [mul_sub, Finset.sum_sub_distrib]
  rw [shared a w (mix a w)]
theorem transfer (a : I → ℝ) (w : I → J → ℝ) (q : J → ℝ) (r : I → J → ℝ) :
    ce (mix a w) q - (∑ i, a i * ce (w i) (r i)) =
    info a w + kl (mix a w) q - ∑ i, a i * kl (w i) (r i) := by
  rw [chain]
  unfold kl
  simp_rw [mul_sub, Finset.sum_sub_distrib]
  ring
theorem excess (a : I → ℝ) (w : I → J → ℝ) (q : J → ℝ) (r : I → J → ℝ) :
    info a w < ce (mix a w) q - (∑ i, a i * ce (w i) (r i)) ↔
    (∑ i, a i * kl (w i) (r i)) < kl (mix a w) q := by
  rw [transfer]
  constructor <;> intro h <;> linarith
end
end Transport
#print axioms Transport.shared
#print axioms Transport.chain
#print axioms Transport.transfer
#print axioms Transport.excess
