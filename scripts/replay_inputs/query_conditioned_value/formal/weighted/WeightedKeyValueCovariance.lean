import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-! Exact real algebra for two weighted projected key–value records. -/

namespace WeightedKeyValueCovariance

/-- The two weights are `p` and `1 - p`. -/
def weightedMean (p x₀ x₁ : ℝ) : ℝ :=
  p * x₀ + (1 - p) * x₁

/-- The paired moment less the product of the separately pooled means. -/
def centeredCovariance (p k₀ k₁ v₀ v₁ : ℝ) : ℝ :=
  weightedMean p (k₀ * v₀) (k₁ * v₁) -
    weightedMean p k₀ k₁ * weightedMean p v₀ v₁

theorem centeredCovariance_factor (p k₀ k₁ v₀ v₁ : ℝ) :
    centeredCovariance p k₀ k₁ v₀ v₁ =
      p * (1 - p) * (k₀ - k₁) * (v₀ - v₁) := by
  unfold centeredCovariance weightedMean
  ring

theorem weightedMean_swap_difference (p v₀ v₁ : ℝ) :
    weightedMean p v₁ v₀ - weightedMean p v₀ v₁ =
      (1 - 2 * p) * (v₀ - v₁) := by
  unfold weightedMean
  ring

theorem centeredCovariance_value_swap (p k₀ k₁ v₀ v₁ : ℝ) :
    centeredCovariance p k₀ k₁ v₁ v₀ =
      -centeredCovariance p k₀ k₁ v₀ v₁ := by
  simp only [centeredCovariance_factor]
  ring

theorem equal_weight_swap (k₀ k₁ v₀ v₁ : ℝ) :
    (weightedMean (1 / 2) k₀ k₁, weightedMean (1 / 2) v₁ v₀) =
      (weightedMean (1 / 2) k₀ k₁, weightedMean (1 / 2) v₀ v₁) ∧
    centeredCovariance (1 / 2) k₀ k₁ v₁ v₀ =
      -centeredCovariance (1 / 2) k₀ k₁ v₀ v₁ := by
  constructor
  · have hmean : weightedMean (1 / 2) v₁ v₀ = weightedMean (1 / 2) v₀ v₁ := by
      unfold weightedMean
      ring
    rw [hmean]
  · exact centeredCovariance_value_swap (1 / 2) k₀ k₁ v₀ v₁

theorem centeredCovariance_zero_iff
    (p k₀ k₁ v₀ v₁ : ℝ) (hp : 0 < p) (hq : p < 1) :
    centeredCovariance p k₀ k₁ v₀ v₁ = 0 ↔ k₀ = k₁ ∨ v₀ = v₁ := by
  have hp_ne : p ≠ 0 := ne_of_gt hp
  have hq_ne : 1 - p ≠ 0 := ne_of_gt (sub_pos.mpr hq)
  simp only [centeredCovariance_factor, mul_eq_zero, hp_ne, hq_ne, false_or, sub_eq_zero]

theorem centeredCovariance_common_shifts (p k₀ k₁ v₀ v₁ keyShift valueShift : ℝ) :
    centeredCovariance p (k₀ + keyShift) (k₁ + keyShift) (v₀ + valueShift) (v₁ + valueShift) =
      centeredCovariance p k₀ k₁ v₀ v₁ := by
  simp only [centeredCovariance_factor]
  ring

theorem centeredCovariance_coordinatewise {ι : Type*} (p : ℝ)
    (k₀ k₁ v₀ v₁ : ι → ℝ) :
    (fun i => centeredCovariance p (k₀ i) (k₁ i) (v₀ i) (v₁ i)) =
      (fun i => p * (1 - p) * (k₀ i - k₁ i) * (v₀ i - v₁ i)) := by
  funext i
  exact centeredCovariance_factor p (k₀ i) (k₁ i) (v₀ i) (v₁ i)

end WeightedKeyValueCovariance

#print axioms WeightedKeyValueCovariance.centeredCovariance_factor
#print axioms WeightedKeyValueCovariance.weightedMean_swap_difference
#print axioms WeightedKeyValueCovariance.centeredCovariance_value_swap
#print axioms WeightedKeyValueCovariance.equal_weight_swap
#print axioms WeightedKeyValueCovariance.centeredCovariance_zero_iff
#print axioms WeightedKeyValueCovariance.centeredCovariance_common_shifts
#print axioms WeightedKeyValueCovariance.centeredCovariance_coordinatewise
