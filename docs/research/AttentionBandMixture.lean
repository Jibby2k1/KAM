import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace AttentionBandMixture

/-- Mix two conditional key distributions with fixed band masses. -/
def mix {K : Type*} (mass : ℝ) (near far : K → ℝ) (key : K) : ℝ :=
  mass * near key + (1 - mass) * far key

theorem nonnegative {K : Type*} (mass : ℝ) (near far : K → ℝ) (key : K)
    (h₀ : 0 ≤ mass) (h₁ : mass ≤ 1) (hn : 0 ≤ near key) (hf : 0 ≤ far key) :
    0 ≤ mix mass near far key :=
  add_nonneg (mul_nonneg h₀ hn) (mul_nonneg (sub_nonneg.mpr h₁) hf)

/-- Conditional distributions of total mass one produce a normalized read. -/
theorem normalized {K : Type*} (keys : Finset K) (mass : ℝ) (near far : K → ℝ)
    (hn : ∑ key ∈ keys, near key = 1) (hf : ∑ key ∈ keys, far key = 1) :
    ∑ key ∈ keys, mix mass near far key = 1 := by
  simp only [mix, Finset.sum_add_distrib, ← Finset.mul_sum, hn, hf]
  ring

/-- Fixing the mixing weight fixes the band's total probability, no matter
how the conditional probability is redistributed within the band. -/
theorem band_mass {K : Type*} (band : Finset K) (mass : ℝ) (near far : K → ℝ)
    (hn : ∑ key ∈ band, near key = 1) (hf : ∑ key ∈ band, far key = 0) :
    ∑ key ∈ band, mix mass near far key = mass := by
  simp only [mix, Finset.sum_add_distrib, ← Finset.mul_sum, hn, hf]
  ring

/-- Any key masked out by both components stays masked under the intervention. -/
theorem masked {K : Type*} (mass : ℝ) (near far : K → ℝ) (key : K)
    (hn : near key = 0) (hf : far key = 0) :
    mix mass near far key = 0 := by
  simp [mix, hn, hf]

/-- An empty band needs no normalized conditional when its mixing weight is zero. -/
theorem empty_near {K : Type*} (near far : K → ℝ) (key : K) :
    mix 0 near far key = far key := by
  simp [mix]

end AttentionBandMixture

#print axioms AttentionBandMixture.nonnegative
#print axioms AttentionBandMixture.normalized
#print axioms AttentionBandMixture.band_mass
#print axioms AttentionBandMixture.masked
#print axioms AttentionBandMixture.empty_near
