import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Reversal
open Real
variable {ι : Type} (s : Finset ι) (p q r : ι → ℝ)
noncomputable def kl (u v : ι → ℝ) :=
  ∑ i ∈ s, u i * (log (u i) - log (v i))
theorem nonnegative (hq : ∀ i ∈ s, 0 < q i) (hr : ∀ i ∈ s, 0 < r i)
    (mass : ∑ i ∈ s, q i = ∑ i ∈ s, r i) : 0 ≤ kl s q r := by
  have eq : ∑ i ∈ s, (q i-r i) = 0 := by rw [Finset.sum_sub_distrib, mass, sub_self]
  rw [← eq]
  apply Finset.sum_le_sum
  intro i hi
  have a := hq i hi
  have b := hr i hi
  have z := mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos b a)) a.le
  rw [Real.log_div b.ne' a.ne',mul_sub, mul_sub, mul_div_cancel₀ _ a.ne'] at z
  linarith
theorem tie [DecidableEq ι] (i j : ι) (hi : i ∈ s) (hj : j ∈ s)
    (hq : ∀ k ∈ s, 0 < q k) (hr : ∀ k ∈ s, 0 < r k)
    (mass : ∑ k ∈ s, q k = ∑ k ∈ s, r k)
    (opposite : p i ≤ p j) (order : r j ≤ r i)
    (equal : q i = q j)
    (move : ∀ k ∈ s, p k - q k =
      (if k = i then (p i - p j)/2 else 0) +
      (if k = j then (p j - p i)/2 else 0)) :
    kl s p q ≤ kl s p r := by
  classical
  have id : kl s p r = kl s p q + kl s q r +
      (p j - p i)/2 * (log (r i) - log (r j)) := by
    have e : kl s p r = kl s p q + kl s q r +
        ∑ k ∈ s, (p k - q k)*(log (q k) - log (r k)) := by
      unfold kl
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro k _
      ring
    rw [e]
    congr 1
    calc
      _ = ∑ k ∈ s, ((if k = i then (p i - p j)/2 else 0) +
          (if k = j then (p j - p i)/2 else 0))*(log (q k) - log (r k)) := by
        apply Finset.sum_congr rfl
        intro k hk
        rw [move k hk]
      _ = _ := by
        simp only [add_mul, ite_mul,zero_mul,Finset.sum_add_distrib]
        simp [hi,hj,equal]
        ring
  rw [id]
  have g := nonnegative s q r hq hr mass
  have h := mul_nonneg (div_nonneg (sub_nonneg.mpr opposite) (by norm_num : (0:ℝ) ≤ 2))
    (sub_nonneg.mpr (Real.log_le_log (hr j hj) order))
  linarith
end Reversal
#print axioms Reversal.nonnegative
#print axioms Reversal.tie
