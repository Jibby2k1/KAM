import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.LocalTransport

variable {Token : Type*}

def mean (s : Finset Token) (p x : Token → ℝ) : ℝ :=
  ∑ i ∈ s, p i * x i

/-- The local log-softmax derivative subtracts one shared normalization term.
An expected derivative depends on the difference between evaluation and
normalization distributions, provided the evaluation weights sum to one. -/
theorem compare_centering (s : Finset Token) (p q x : Token → ℝ)
    (hq : ∑ i ∈ s, q i = 1) :
    mean s q (fun i => x i - mean s p x) = mean s q x - mean s p x := by
  unfold mean
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hq, one_mul]

theorem same_forecast_cancels (s : Finset Token) (p x : Token → ℝ)
    (hp : ∑ i ∈ s, p i = 1) :
    mean s p (fun i => x i - mean s p x) = 0 := by
  rw [compare_centering s p p x hp, sub_self]

/-- For a direction parallel to the RMS normalization anchor, the unscaled
numerator is attenuated by the stabilizing epsilon divided by total energy. -/
theorem radial_damping (anchor alpha energy epsilon : ℝ)
    (h : energy + epsilon ≠ 0) :
    alpha*anchor - anchor*(alpha*energy/(energy+epsilon)) =
      alpha*anchor*epsilon/(energy+epsilon) := by
  field_simp [h]
  ring

/-- Compute the same scalar through one forecast-weighted direction in hidden
coordinates instead of writing out a score change for every token. -/
theorem weighted_readout_dual {Coordinate : Type*}
    (tokens : Finset Token) (coordinates : Finset Coordinate)
    (q : Token → ℝ) (unembed : Token → Coordinate → ℝ)
    (direction : Coordinate → ℝ) :
    (∑ t ∈ tokens, q t * ∑ j ∈ coordinates, unembed t j * direction j) =
      ∑ j ∈ coordinates, (∑ t ∈ tokens, q t * unembed t j) * direction j := by
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro t _
  ring

end KAM.LocalTransport

#print axioms KAM.LocalTransport.compare_centering
#print axioms KAM.LocalTransport.same_forecast_cancels
#print axioms KAM.LocalTransport.radial_damping

#print axioms KAM.LocalTransport.weighted_readout_dual
