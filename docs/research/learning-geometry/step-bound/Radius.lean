import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Radius
open Real
variable {ι : Type} (s : Finset ι) (q r p v : ι → ℝ)
noncomputable def D (a b : ι → ℝ) := ∑ i ∈ s, a i * (log (a i) - log (b i))
theorem positive (hq : ∀ i ∈ s, 0 ≤ q i) (hr : ∀ i ∈ s, 0 < r i)
    (a : ∑ i ∈ s, q i = 1) (b : ∑ i ∈ s, r i = 1) : 0 ≤ D s q r := by
  have t : (∑ i ∈ s, (q i - r i)) ≤ D s q r := by
    apply Finset.sum_le_sum
    intro i hi
    rcases (hq i hi).eq_or_lt with h|h
    · rw [← h];simp [(hr i hi).le]
    have k := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos (hr i hi) h)) h.le
    rw [log_div (hr i hi).ne' h.ne', mul_sub (q i) (r i/q i), mul_div_cancel₀ _ h.ne',mul_one] at k
    linarith
  rwa [Finset.sum_sub_distrib, a, b, sub_self] at t

theorem tilt (t c : ℝ)
    (h : ∀ i ∈ s, log (r i) - log (p i) = c - t * v i)
    (a : ∑ i ∈ s, q i = 1) :
    D s q p = D s q r + c - t * ∑ i ∈ s, q i * v i := by
  have aux : D s q p = D s q r + c * (∑ i ∈ s, q i) - t * ∑ i ∈ s, q i * v i := by
    unfold D
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [show log (p i) = log (r i) - (c - t*v i) by linarith [h i hi]]
    ring
  rwa [a,mul_one] at aux

theorem minimal (t c : ℝ)
    (h : ∀ i ∈ s, log (r i / p i) = c - t * v i)
    (hq : ∀ i ∈ s, 0 ≤ q i) (hr : ∀ i ∈ s, 0 < r i) (hp : ∀ i ∈ s, 0 < p i)
    (a : ∑ i ∈ s, q i = 1) (b : ∑ i ∈ s, r i = 1)
    (e : ∑ i ∈ s, r i * v i = 0) (cross : t * ∑ i ∈ s, q i * v i ≤ 0) :
    D s r p ≤ D s q p := by
  have ratio : ∀ i ∈ s, log (r i) - log (p i) = c - t * v i := by
    intro i hi
    rw [← log_div (hr i hi).ne' (hp i hi).ne']
    exact h i hi
  have z : D s r r = 0 := by simp [D]
  rw [tilt s r r p v t c ratio b, tilt s q r p v t c ratio a, e, z]
  linarith [positive s q r hq hr a b]
#print axioms positive
#print axioms tilt
#print axioms minimal
end Radius
