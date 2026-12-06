import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace SupportPreservingRead

variable {ι : Type*} [DecidableEq ι]

noncomputable def update (s : Finset ι) (p c : ι → ℝ) (g : ℝ) (i : ι) : ℝ :=
  if i ∈ s then (1-g)*p i + g*(∑ j ∈ s, p j)*c i else p i

theorem miss_exact (s : Finset ι) (p c : ι → ℝ) (g : ℝ) (i : ι) (hi : i ∉ s) :
    update s p c g i = p i := by simp [update, hi]

theorem hit_delta (s : Finset ι) (p c : ι → ℝ) (g : ℝ) (i : ι) (hi : i ∈ s) :
    update s p c g i - p i = g*((∑ j ∈ s, p j)*c i-p i) := by
  simp [update, hi]
  ring

theorem support_mass_conserved (s : Finset ι) (p c : ι → ℝ) (g : ℝ)
    (h : ∑ j ∈ s, c j = 1) : ∑ i ∈ s, update s p c g i = ∑ i ∈ s, p i := by
  calc
    _ = ∑ i ∈ s, ((1-g)*p i + g*(∑ j ∈ s, p j)*c i) := by
      apply Finset.sum_congr rfl
      intro i hi
      simp [update, hi]
    _ = _ := by
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, h]
      ring

theorem distribution_mass_conserved (s ambient : Finset ι) (hs : s ⊆ ambient)
    (p c : ι → ℝ) (g : ℝ) (h : ∑ j ∈ s, c j = 1) :
    ∑ i ∈ ambient, update s p c g i = ∑ i ∈ ambient, p i := by
  have hoff : ∑ i ∈ ambient \ s, update s p c g i = ∑ i ∈ ambient \ s, p i := by
    apply Finset.sum_congr rfl
    intro i hi
    exact miss_exact s p c g i (Finset.mem_sdiff.mp hi).2
  rw [← Finset.sum_sdiff hs, hoff, support_mass_conserved s p c g h,
    Finset.sum_sdiff hs]

theorem nonnegative (s : Finset ι) (p c : ι → ℝ) (g : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hc : ∀ i, 0 ≤ c i) (hg : 0 ≤ g) (hg' : g ≤ 1) (i : ι) :
    0 ≤ update s p c g i := by
  by_cases hi : i ∈ s
  · rw [update, if_pos hi]
    exact add_nonneg (mul_nonneg (sub_nonneg.mpr hg') (hp i))
      (mul_nonneg (mul_nonneg hg (Finset.sum_nonneg fun j _ => hp j)) (hc i))
  · rw [miss_exact s p c g i hi]
    exact hp i

theorem miss_log_loss_exact (s : Finset ι) (p c : ι → ℝ) (g : ℝ) (i : ι) (hi : i ∉ s) :
    -Real.log (update s p c g i) = -Real.log (p i) := by
  rw [miss_exact s p c g i hi]

/-- The gain for a hit splits into a change in membership mass and a
change in the normalized distribution conditional on membership. -/
theorem gain_decomposition (p q sp sq : ℝ)
    (hp : 0 < p) (hq : 0 < q) (hsp : 0 < sp) (hsq : 0 < sq) :
    Real.log (q/p) = Real.log (sq/sp) + Real.log ((q/sq)/(p/sp)) := by
  rw [← Real.log_mul (div_pos hsq hsp).ne' (div_pos (div_pos hq hsq) (div_pos hp hsp)).ne']
  congr 1
  field_simp

end SupportPreservingRead

#print axioms SupportPreservingRead.miss_exact
#print axioms SupportPreservingRead.hit_delta
#print axioms SupportPreservingRead.support_mass_conserved
#print axioms SupportPreservingRead.distribution_mass_conserved
#print axioms SupportPreservingRead.nonnegative
#print axioms SupportPreservingRead.miss_log_loss_exact

#print axioms SupportPreservingRead.gain_decomposition
