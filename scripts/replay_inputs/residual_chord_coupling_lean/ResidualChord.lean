import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Data.Finset.Range
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.ResidualChord

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

noncomputable def midpoint (x y : E) : E := (1 / 2 : ℝ) • (x + y)

noncomputable def scoreDeficit (score : E → ℝ) (x y : E) : ℝ :=
  score (midpoint x y) - (score x + score y) / 2

/-- The transported local midpoint residual equals the difference of adjacent cut deficits. -/
theorem adjacent_cut (segment : E → E) (suffix : E → ℝ) (zero full : E) :
    scoreDeficit (suffix ∘ segment) zero full - scoreDeficit suffix (segment zero) (segment full) =
      suffix (segment (midpoint zero full)) - suffix (midpoint (segment zero) (segment full)) := by
  simp only [scoreDeficit, Function.comp_apply]
  ring

/-- A true affine response has zero midpoint deficit. -/
theorem affine_suffix_deficit (linear : E →ₗ[ℝ] ℝ) (bias : ℝ) (x y : E) :
    scoreDeficit (fun z => linear z + bias) x y = 0 := by
  simp only [scoreDeficit, midpoint, map_smul, map_add, smul_eq_mul]
  ring

/-- With an affine suffix, the local term is precisely the observed projection of the defect. -/
theorem affine_suffix_projection (segment : E → E) (linear : E →ₗ[ℝ] ℝ) (bias : ℝ) (x y : E) :
    scoreDeficit ((fun z => linear z + bias) ∘ segment) x y =
      linear (segment (midpoint x y) - midpoint (segment x) (segment y)) := by
  rw [← sub_zero (scoreDeficit ((fun z => linear z + bias) ∘ segment) x y),
      ← affine_suffix_deficit linear bias (segment x) (segment y), adjacent_cut, map_sub]
  ring

/-- An internal change in the kernel of an affine suffix can be invisible at the readout. -/
theorem invisible_hidden_midpoint_defect (segment : E → E) (linear : E →ₗ[ℝ] ℝ) (bias : ℝ)
    (x y : E) (h : linear (segment (midpoint x y) - midpoint (segment x) (segment y)) = 0) :
    scoreDeficit ((fun z => linear z + bias) ∘ segment) x y = 0 := by
  rwa [affine_suffix_projection]

/-- Signed local differences telescope over any finite, ordered set of fixed cuts. -/
theorem telescope_cuts (profile : ℕ → ℝ) (n : ℕ) :
    (∑ i ∈ Finset.range n, (profile i - profile (i + 1))) = profile 0 - profile n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ih]
    ring

/-- A bound on each cut error propagates to an adjacent segment with their sum. -/
theorem segment_error (atLeft atRight measuredLeft measuredRight eLeft eRight : ℝ)
    (hL : |measuredLeft - atLeft| ≤ eLeft) (hR : |measuredRight - atRight| ≤ eRight) :
    |(measuredLeft - measuredRight) - (atLeft - atRight)| ≤ eLeft + eRight := by
  have heq : (measuredLeft - measuredRight) - (atLeft - atRight) =
      (measuredLeft - atLeft) + (atRight - measuredRight) := by ring
  rw [heq]
  exact (abs_add_le _ _).trans (add_le_add hL (by simpa [abs_sub_comm] using hR))

/-- A segment sign is certified by errors on its two neighboring cuts. -/
theorem segment_positive (atLeft atRight measuredLeft measuredRight eLeft eRight : ℝ)
    (hL : |measuredLeft - atLeft| ≤ eLeft) (hR : |measuredRight - atRight| ≤ eRight)
    (margin : eLeft + eRight < measuredLeft - measuredRight) : 0 < atLeft - atRight := by
  have hb := (abs_le.mp (segment_error atLeft atRight measuredLeft measuredRight eLeft eRight hL hR)).2
  linarith

/-- Endpoint replay error shared across cuts cancels exactly in their differences. -/
theorem shared_endpoint_bias_cancels (atLeft atRight reference : ℝ) :
    (atLeft - reference) - (atRight - reference) = atLeft - atRight := by ring

end KAM.ResidualChord
