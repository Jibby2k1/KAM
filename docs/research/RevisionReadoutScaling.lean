import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

/-!
The exact output of a deterministic decoder is fixed on each observable-state
fiber. Coordinate standardization with nonzero scales also preserves the
function class of affine readouts under exact arithmetic. These statements
separate finite-panel retention and expressivity from trained performance.
-/

namespace KAM.RevisionReadoutScaling

open scoped BigOperators

/-- Given a fallback output, a deterministic decoder can solve all cases iff
their output is constant on fibers of the actual observation. -/
theorem exact_decoder_iff_fiber_consistent {Case Obs Answer : Type*}
    (observe : Case → Obs) (gold : Case → Answer) (fallback : Answer) :
    (∃ decode : Obs → Answer, ∀ i, decode (observe i) = gold i) ↔
      ∀ i j, observe i = observe j → gold i = gold j := by
  classical
  constructor
  · rintro ⟨decode, correct⟩ i j same
    rw [← correct i, ← correct j, same]
  · intro consistent
    let decode : Obs → Answer := fun x =>
      if found : ∃ i, observe i = x then gold (Classical.choose found) else fallback
    refine ⟨decode, fun i => ?_⟩
    have found : ∃ j, observe j = observe i := ⟨i, rfl⟩
    rw [show decode (observe i) = gold (Classical.choose found) by simp [decode, found]]
    exact consistent _ _ (Classical.choose_spec found)

variable {Coordinate : Type*} [Fintype Coordinate]

def score (weight : Coordinate → ℝ) (bias : ℝ) (input : Coordinate → ℝ) : ℝ :=
  bias + ∑ i, weight i * input i

noncomputable def standard (center scale input : Coordinate → ℝ) : Coordinate → ℝ :=
  fun i => (input i - center i) / scale i

/-- Pull an affine head on standardized coordinates back to the original ones. -/
theorem standardized_score_as_raw (center scale weight input : Coordinate → ℝ) (bias : ℝ) :
    score weight bias (standard center scale input) =
      score (fun i => weight i / scale i)
        (bias - ∑ i, weight i / scale i * center i) input := by
  unfold score standard
  simp only [div_eq_mul_inv]
  have split : (∑ i, weight i * ((input i - center i) * (scale i)⁻¹)) =
      (∑ i, weight i * (scale i)⁻¹ * input i) - ∑ i, weight i * (scale i)⁻¹ * center i := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [split]
  ring

/-- Every raw affine head can be represented in standardized coordinates when
the coordinate scale is invertible. The identity is pointwise on all inputs. -/
theorem raw_score_as_standardized (center scale weight input : Coordinate → ℝ) (bias : ℝ)
    (nonzero : ∀ i, scale i ≠ 0) :
    score weight bias input =
      score (fun i => weight i * scale i) (bias + ∑ i, weight i * center i)
        (standard center scale input) := by
  rw [standardized_score_as_raw]
  have weights : (fun i => weight i * scale i / scale i) = weight := by
    funext i
    exact mul_div_cancel_right₀ (weight i) (nonzero i)
  have sums : (∑ i, weight i * scale i / scale i * center i) = ∑ i, weight i * center i := by
    apply Finset.sum_congr rfl
    intro i _
    rw [mul_div_cancel_right₀ (weight i) (nonzero i)]
  rw [weights, sums, add_sub_cancel_right]


/-- An existing strict sign margin has the same value under exact coordinate
standardization with the transformed coefficients. -/
theorem strict_sign_margin_iff_standardized
    (center scale weight input : Coordinate → ℝ) (bias sign : ℝ)
    (nonzero : ∀ i, scale i ≠ 0) :
    0 < sign * score weight bias input ↔
      0 < sign * score (fun i => weight i * scale i) (bias + ∑ i, weight i * center i)
        (standard center scale input) := by
  rw [← raw_score_as_standardized center scale weight input bias nonzero]

end KAM.RevisionReadoutScaling
