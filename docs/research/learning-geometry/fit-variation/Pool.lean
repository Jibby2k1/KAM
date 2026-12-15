import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Pool
open Real
variable {K M : Type} [Fintype K] [Fintype M]
noncomputable def kl (p q : K → ℝ) : ℝ := ∑ k, p k * (log (p k) - log (q k))
theorem difference (p g : K → ℝ) (q : M → K → ℝ) (w : M → ℝ) (c : ℝ)
    (hp : ∑ k, p k = 1) (hw : ∑ m, w m = 1)
    (h : ∀ k, log (g k) = (∑ m, w m * log (q m k)) + c) :
    ∑ m, w m * kl p (q m) = kl p g + c := by
  unfold kl
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  have localEq (k : K) : ∑ m, w m * (p k * (log (p k) - log (q m k))) =
      p k * (log (p k) - log (g k)) + p k * c := by
    simp_rw [show ∀ m, w m * (p k * (log (p k) - log (q m k))) =
        p k * (w m * log (p k) - w m * log (q m k)) from fun m => by ring]
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.sum_mul, hw, h k]
    ring
  simp_rw [localEq]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, hp, one_mul]
theorem split (p g : K → ℝ) (q : M → K → ℝ) (w : M → ℝ) (c : ℝ)
    (hp : ∑ k, p k = 1) (hg : ∑ k, g k = 1) (hw : ∑ m, w m = 1)
    (h : ∀ k, log (g k) = (∑ m, w m * log (q m k)) + c) :
    ∑ m, w m * kl p (q m) = kl p g + ∑ m, w m * kl g (q m) := by
  rw [difference p g q w c hp hw h, difference g g q w c hg hw h]
  simp [kl]
theorem nonnegative (g q : K → ℝ) (hg : ∀ k, 0 < g k) (hq : ∀ k, 0 < q k)
    (gn : ∑ k, g k = 1) (qn : ∑ k, q k = 1) : 0 ≤ kl g q := by
  calc
    0 = ∑ k, (g k - q k) := by rw [Finset.sum_sub_distrib, gn, qn, sub_self]
    _ ≤ kl g q := by
      apply Finset.sum_le_sum
      intro k _
      have a := log_le_sub_one_of_pos (div_pos (hq k) (hg k))
      rw [log_div (hq k).ne' (hg k).ne'] at a
      have b := mul_le_mul_of_nonneg_right a (hg k).le
      rw [sub_mul, sub_mul, div_mul_cancel₀ _ (hg k).ne', one_mul] at b
      linarith
end Pool
#print axioms Pool.difference
#print axioms Pool.split
#print axioms Pool.nonnegative
