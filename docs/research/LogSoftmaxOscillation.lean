import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
### Exact common-shift geometry of finite log probabilities

`SoftmaxStability.lean` bounds one token's negative log probability from a
supplied logit interval and gives a margin guarantee. Here the endpoints are
attained extrema, and the normalization offset gives the exact maximum error
of the entire log-probability vector. All quantities are real and refer to a
fixed pair of score vectors on the same nonempty finite vocabulary.
-/

namespace KAM.LogSoftmaxOscillation

open scoped BigOperators

variable {I : Type*}

noncomputable def logPartition (s : Finset I) (score : I → ℝ) : ℝ :=
  Real.log (∑ i ∈ s, Real.exp (score i))

noncomputable def logProbability (s : Finset I) (score : I → ℝ) (i : I) : ℝ :=
  score i - logPartition s score

noncomputable def displacement (before after : I → ℝ) (i : I) : ℝ := after i - before i

noncomputable def partitionShift (s : Finset I) (before after : I → ℝ) : ℝ :=
  logPartition s after - logPartition s before

noncomputable def oscillation (s : Finset I) (h : s.Nonempty) (d : I → ℝ) : ℝ :=
  s.sup' h d - s.inf' h d

private theorem normalized_exp_total (s : Finset I) (h : s.Nonempty) (score : I → ℝ) :
    (∑ i ∈ s, Real.exp (logProbability s score i)) = 1 := by
  have pos : 0 < ∑ i ∈ s, Real.exp (score i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos (score i)) h
  simp only [logProbability, logPartition, Real.exp_sub, Real.exp_log pos, div_eq_mul_inv,
    ← Finset.sum_mul]
  exact mul_inv_cancel₀ pos.ne'

theorem log_probability_displacement (s : Finset I) (before after : I → ℝ) (i : I) :
    logProbability s after i - logProbability s before i =
      displacement before after i - partitionShift s before after := by
  unfold logProbability displacement partitionShift
  ring

/-- Subtracting the normalization shift preserves all pairwise differences in the drifts. -/
theorem pairwise_displacement_preserved (s : Finset I) (before after : I → ℝ) (i j : I) :
    (logProbability s after i - logProbability s before i) -
        (logProbability s after j - logProbability s before j) =
      displacement before after i - displacement before after j := by
  rw [log_probability_displacement, log_probability_displacement]
  ring

/-- Normalization puts the log-partition shift between the smallest and largest logit changes. -/
theorem partition_shift_in_displacement_range (s : Finset I) (h : s.Nonempty) (before after : I → ℝ) :
    s.inf' h (displacement before after) ≤ partitionShift s before after ∧
      partitionShift s before after ≤ s.sup' h (displacement before after) := by
  constructor
  · by_contra! below
    have strictly : (∑ i ∈ s, Real.exp (logProbability s before i)) <
        ∑ i ∈ s, Real.exp (logProbability s after i) := by
      apply Finset.sum_lt_sum_of_nonempty h
      intro i hi
      apply Real.exp_lt_exp.mpr
      have hl := Finset.inf'_le (displacement before after) hi
      linarith [log_probability_displacement s before after i]
    rw [normalized_exp_total s h before, normalized_exp_total s h after] at strictly
    exact (lt_irrefl 1) strictly
  · by_contra! above
    have strictly : (∑ i ∈ s, Real.exp (logProbability s after i)) <
        ∑ i ∈ s, Real.exp (logProbability s before i) := by
      apply Finset.sum_lt_sum_of_nonempty h
      intro i hi
      apply Real.exp_lt_exp.mpr
      have hu := Finset.le_sup' (displacement before after) hi
      linarith [log_probability_displacement s before after i]
    rw [normalized_exp_total s h before, normalized_exp_total s h after] at strictly
    exact (lt_irrefl 1) strictly

private theorem max_absolute_centered (s : Finset I) (h : s.Nonempty) (d : I → ℝ) (c : ℝ) :
    s.sup' h (fun i => |d i - c|) = max (c - s.inf' h d) (s.sup' h d - c) := by
  apply le_antisymm
  · apply (Finset.sup'_le_iff h _).2
    intro i hi
    apply abs_le.mpr
    have lo := Finset.inf'_le d hi
    have up := Finset.le_sup' d hi
    exact ⟨by linarith [le_max_left (c - s.inf' h d) (s.sup' h d - c)],
      by linarith [le_max_right (c - s.inf' h d) (s.sup' h d - c)]⟩
  · apply max_le
    · obtain ⟨i, hi, eq⟩ := Finset.exists_mem_eq_inf' h d
      rw [eq]
      exact (by linarith [neg_le_abs (d i - c)] : c - d i ≤ |d i - c|).trans
        (Finset.le_sup' (fun i => |d i - c|) hi)
    · obtain ⟨i, hi, eq⟩ := Finset.exists_mem_eq_sup' h d
      rw [eq]
      exact (le_abs_self _).trans (Finset.le_sup' (fun i => |d i - c|) hi)

/-- Exact maximum absolute log-probability drift, with its true shift from normalization. -/
theorem maximum_log_probability_drift_exact (s : Finset I) (h : s.Nonempty) (before after : I → ℝ) :
    s.sup' h (fun i => |logProbability s after i - logProbability s before i|) =
      max (partitionShift s before after - s.inf' h (displacement before after))
        (s.sup' h (displacement before after) - partitionShift s before after) := by
  simp_rw [log_probability_displacement]
  exact max_absolute_centered s h (displacement before after) (partitionShift s before after)

/-- The maximum absolute log-probability error lies between half and all of the logit span. -/
theorem maximum_log_probability_drift_bounds (s : Finset I) (h : s.Nonempty) (before after : I → ℝ) :
    oscillation s h (displacement before after) / 2 ≤
        s.sup' h (fun i => |logProbability s after i - logProbability s before i|) ∧
      s.sup' h (fun i => |logProbability s after i - logProbability s before i|) ≤
        oscillation s h (displacement before after) := by
  rw [maximum_log_probability_drift_exact]
  unfold oscillation
  constructor
  · have left := le_max_left (partitionShift s before after - s.inf' h (displacement before after))
        (s.sup' h (displacement before after) - partitionShift s before after)
    have right := le_max_right (partitionShift s before after - s.inf' h (displacement before after))
        (s.sup' h (displacement before after) - partitionShift s before after)
    linarith
  · have range := partition_shift_in_displacement_range s h before after
    exact max_le (by linarith [range.2]) (by linarith [range.1])

/-- Every vocabulary entry obeys the attained, common-shift-invariant span bound. -/
theorem log_probability_drift_le_oscillation (s : Finset I) (h : s.Nonempty) (before after : I → ℝ)
    (i : I) (hi : i ∈ s) :
    |logProbability s after i - logProbability s before i| ≤ oscillation s h (displacement before after) :=
  (Finset.le_sup' (fun j => |logProbability s after j - logProbability s before j|) hi).trans
    (maximum_log_probability_drift_bounds s h before after).2

/-- Midrange centering minimizes the maximum absolute displacement. -/
theorem optimal_centered_radius (s : Finset I) (h : s.Nonempty) (d : I → ℝ) :
    (s.sup' h (fun i => |d i - (s.inf' h d + s.sup' h d) / 2|) = oscillation s h d / 2) ∧
      (∀ c : ℝ, oscillation s h d / 2 ≤ s.sup' h (fun i => |d i - c|)) := by
  unfold oscillation
  constructor
  · rw [max_absolute_centered]
    apply le_antisymm
    · exact max_le (by linarith) (by linarith)
    · have lower := le_max_left
        ((s.inf' h d + s.sup' h d) / 2 - s.inf' h d)
        (s.sup' h d - (s.inf' h d + s.sup' h d) / 2)
      linarith
  · intro c
    rw [max_absolute_centered]
    have lower := le_max_left (c - s.inf' h d) (s.sup' h d - c)
    have upper := le_max_right (c - s.inf' h d) (s.sup' h d - c)
    linarith

/-- Equality of normalized log probabilities holds exactly for a common logit shift. -/
theorem log_probability_equality_iff_common_shift (s : Finset I) (h : s.Nonempty) (before after : I → ℝ) :
    (∀ i ∈ s, logProbability s after i = logProbability s before i) ↔
      ∃ c : ℝ, ∀ i ∈ s, after i = before i + c := by
  constructor
  · intro eq
    refine ⟨partitionShift s before after, ?_⟩
    intro i hi
    have d := log_probability_displacement s before after i
    rw [eq i hi, sub_self] at d
    unfold displacement at d
    linarith
  · rintro ⟨c, eq⟩
    have constant : ∀ i ∈ s, displacement before after i = c := by
      intro i hi
      unfold displacement
      linarith [eq i hi]
    have lower : c ≤ s.inf' h (displacement before after) :=
      (Finset.le_inf'_iff h _).2 (fun i hi => (constant i hi).ge)
    have upper : s.sup' h (displacement before after) ≤ c :=
      (Finset.sup'_le_iff h _).2 (fun i hi => (constant i hi).le)
    have range := partition_shift_in_displacement_range s h before after
    have shift : partitionShift s before after = c :=
      le_antisymm (range.2.trans upper) (lower.trans range.1)
    intro i hi
    exact sub_eq_zero.mp (by rw [log_probability_displacement, constant i hi, shift, sub_self])

/-- A strict old margin greater than the attained drift span preserves the winner. -/
theorem strict_log_probability_argmax_of_oscillation (s : Finset I) (h : s.Nonempty)
    (before after : I → ℝ) (winner : I) (hw : winner ∈ s)
    (margin : ∀ i ∈ s, i ≠ winner → oscillation s h (displacement before after) < before winner - before i) :
    ∀ i ∈ s, i ≠ winner → logProbability s after i < logProbability s after winner := by
  intro i hi other
  have lo := Finset.inf'_le (displacement before after) hw
  have up := Finset.le_sup' (displacement before after) hi
  have gap := margin i hi other
  unfold oscillation at gap
  unfold displacement at lo up gap
  unfold logProbability
  linarith

end KAM.LogSoftmaxOscillation
