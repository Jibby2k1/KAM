import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.WriteShadowTangent

open scoped BigOperators

noncomputable def h : Fin 4 → ℝ := ![1, -1, 0, 0]
noncomputable def g : Fin 4 → ℝ := ![0, 0, 1, -1]
noncomputable def values : Fin 4 → ℝ := ![1, 0, 3, 2]

@[local simp] private theorem h_0 : h 0 = 1 := rfl
@[local simp] private theorem h_1 : h 1 = -1 := rfl
@[local simp] private theorem h_2 : h 2 = 0 := rfl
@[local simp] private theorem h_3 : h 3 = 0 := rfl
@[local simp] private theorem g_0 : g 0 = 0 := rfl
@[local simp] private theorem g_1 : g 1 = 0 := rfl
@[local simp] private theorem g_2 : g 2 = 1 := rfl
@[local simp] private theorem g_3 : g 3 = -1 := rfl
@[local simp] private theorem values_0 : values 0 = 1 := rfl
@[local simp] private theorem values_1 : values 1 = 0 := rfl
@[local simp] private theorem values_2 : values 2 = 3 := rfl
@[local simp] private theorem values_3 : values 3 = 2 := rfl

noncomputable def average (scores : Fin 4 → ℝ) : ℝ :=
  (∑ i, scores i) / 4

noncomputable def uniformInner (a b : Fin 4 → ℝ) : ℝ :=
  average (fun i => a i * b i)

noncomputable def uniformRMS (a : Fin 4 → ℝ) : ℝ :=
  Real.sqrt (uniformInner a a)

noncomputable def tiltedWrite (direction : Fin 4 → ℝ) (beta : ℝ) : ℝ :=
  (∑ i, Real.exp (beta * direction i) * values i) / ∑ i, Real.exp (beta * direction i)

theorem four_slot_centered_and_orthogonal :
    average h = 0 ∧ average g = 0 ∧ uniformInner h g = 0 := by
  norm_num [average, uniformInner, Fin.sum_univ_four]

theorem four_slot_equal_rms :
    uniformRMS h = Real.sqrt (1 / 2) ∧ uniformRMS g = Real.sqrt (1 / 2) ∧
    Real.sqrt (1 / 2 : ℝ) < 1 := by
  have eh : uniformInner h h = 1 / 2 := by norm_num [uniformInner, average, Fin.sum_univ_four]
  have eg : uniformInner g g = 1 / 2 := by norm_num [uniformInner, average, Fin.sum_univ_four]
  exact ⟨congrArg Real.sqrt eh, congrArg Real.sqrt eg,
    (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)⟩

theorem four_slot_equal_covariance :
    uniformInner h values = 1 / 4 ∧ uniformInner g values = 1 / 4 := by
  norm_num [uniformInner, average, Fin.sum_univ_four]

noncomputable def partition (beta : ℝ) : ℝ := 2 + Real.exp beta + Real.exp (-beta)

theorem four_slot_write_closed_forms (beta : ℝ) :
    tiltedWrite h beta = (Real.exp beta + 5) / partition beta ∧
    tiltedWrite g beta = (1 + 3 * Real.exp beta + 2 * Real.exp (-beta)) / partition beta := by
  constructor <;> unfold tiltedWrite partition <;> rw [Fin.sum_univ_four, Fin.sum_univ_four] <;>
    norm_num [Real.exp_zero] <;> ring

private theorem partition_positive (beta : ℝ) : 0 < partition beta := by
  unfold partition
  linarith only [Real.exp_pos beta, Real.exp_pos (-beta)]

private theorem opposite_exp_slope :
    HasDerivAt (fun beta : ℝ => Real.exp (-beta)) (-1) 0 := by
  simpa using (hasDerivAt_id (0 : ℝ)).neg.exp

private theorem partition_slope : HasDerivAt partition 0 0 := by
  have hf : HasDerivAt Real.exp 1 0 := by simpa using Real.hasDerivAt_exp 0
  simpa [partition] using (hf.const_add (2 : ℝ)).add opposite_exp_slope

theorem four_slot_write_tangent_h : HasDerivAt (tiltedWrite h) (1 / 4) 0 := by
  have hf : HasDerivAt Real.exp 1 0 := by simpa using Real.hasDerivAt_exp 0
  have ratio := (hf.add_const (5 : ℝ)).div partition_slope (partition_positive 0).ne'
  have clean : HasDerivAt (fun b => (Real.exp b + 5) / partition b) (1 / 4) 0 := by
    convert ratio using 1
    norm_num [partition]
  convert clean using 1
  funext b
  exact (four_slot_write_closed_forms b).1

theorem four_slot_write_tangent_g : HasDerivAt (tiltedWrite g) (1 / 4) 0 := by
  have hf : HasDerivAt Real.exp 1 0 := by simpa using Real.hasDerivAt_exp 0
  have numerator : HasDerivAt (fun b => 1 + 3 * Real.exp b + 2 * Real.exp (-b)) 1 0 := by
    convert ((hf.const_mul (3 : ℝ)).const_add (1 : ℝ)).add
      (opposite_exp_slope.const_mul (2 : ℝ)) using 1
    norm_num
  have ratio := numerator.div partition_slope (partition_positive 0).ne'
  have clean :
      HasDerivAt (fun b => (1 + 3 * Real.exp b + 2 * Real.exp (-b)) / partition b) (1 / 4) 0 := by
    convert ratio using 1
    norm_num [partition]
  convert clean using 1
  funext b
  exact (four_slot_write_closed_forms b).2

theorem four_slot_exact_gap (beta : ℝ) :
    tiltedWrite g beta - tiltedWrite h beta =
      2 * (Real.exp beta + Real.exp (-beta) - 2) / partition beta := by
  rw [(four_slot_write_closed_forms beta).1, (four_slot_write_closed_forms beta).2, ← sub_div]
  congr 1
  ring

theorem exponential_pair_excess_square (beta : ℝ) :
    Real.exp beta + Real.exp (-beta) - 2 = (Real.exp beta - 1) ^ 2 / Real.exp beta := by
  have identity : Real.exp (-beta) * Real.exp beta = 1 := by
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
  apply (eq_div_iff (Real.exp_pos beta).ne').mpr
  linear_combination identity

theorem four_slot_positive_gap (beta : ℝ) (nonzero : beta ≠ 0) :
    0 < tiltedWrite g beta - tiltedWrite h beta := by
  have exp_ne_one : Real.exp beta ≠ 1 := fun he => nonzero (Real.exp_injective (by simpa using he))
  have square_positive := sq_pos_of_ne_zero (sub_ne_zero.mpr exp_ne_one)
  rw [four_slot_exact_gap, exponential_pair_excess_square]
  exact div_pos (mul_pos (by norm_num) (div_pos square_positive (Real.exp_pos beta)))
    (partition_positive beta)

theorem four_slot_gap_zero_iff (beta : ℝ) :
    tiltedWrite g beta - tiltedWrite h beta = 0 ↔ beta = 0 := by
  constructor
  · intro eq
    by_contra hn
    exact (four_slot_positive_gap beta hn).ne' eq
  · rintro rfl
    norm_num [four_slot_exact_gap, partition]

theorem four_slot_gap_ratio (beta : ℝ) :
    tiltedWrite g beta - tiltedWrite h beta =
      2 * ((Real.exp beta - 1) / (Real.exp beta + 1)) ^ 2 := by
  let t := Real.exp beta
  have tpos : 0 < t := Real.exp_pos beta
  have tplus : t + 1 ≠ 0 := (show 0 < t + 1 by linarith only [tpos]).ne'
  have part : partition beta = (t + 1) ^ 2 / t := by
    simp only [partition, Real.exp_neg, ← show t = Real.exp beta from rfl]
    field_simp [tpos.ne']
    ring
  rw [four_slot_exact_gap, exponential_pair_excess_square, part]
  change 2 * ((t - 1) ^ 2 / t) / ((t + 1) ^ 2 / t) = 2 * ((t - 1) / (t + 1)) ^ 2
  field_simp [tpos.ne', tplus]

/-- Tangent agreement leaves a nonzero quadratic response difference, with explicit coefficient. -/
theorem four_slot_gap_quadratic_limit :
    Filter.Tendsto (fun beta => (tiltedWrite g beta - tiltedWrite h beta) / beta ^ 2)
      (nhdsWithin (0 : ℝ) ({0} : Set ℝ)ᶜ) (nhds (1 / 2)) := by
  let punctured : Filter ℝ := nhdsWithin (0 : ℝ) ({0} : Set ℝ)ᶜ
  have rate : Filter.Tendsto (fun beta => (Real.exp beta - 1) / beta)
      punctured (nhds (1 : ℝ)) := by
    have derivative : HasDerivAt Real.exp 1 0 := by simpa using Real.hasDerivAt_exp 0
    have slopes := hasDerivAt_iff_tendsto_slope.mp derivative
    have formula : slope Real.exp 0 = (fun beta => (Real.exp beta - 1) / beta) := by
      funext beta
      rw [slope_def_field, Real.exp_zero, sub_zero]
    rw [formula] at slopes
    exact slopes
  have expLimit : Filter.Tendsto Real.exp punctured (nhds (1 : ℝ)) := by
    have continuous :=
      (Real.hasDerivAt_exp 0).continuousAt.continuousWithinAt (s := ({0} : Set ℝ)ᶜ)
    change Filter.Tendsto Real.exp punctured (nhds (Real.exp 0)) at continuous
    simpa only [Real.exp_zero] using continuous
  have ratio := ((rate.pow 2).const_mul 2).div ((expLimit.add_const 1).pow 2) (by norm_num)
  change Filter.Tendsto
    (fun b => 2 * ((Real.exp b - 1) / b) ^ 2 / (Real.exp b + 1) ^ 2) punctured
    (nhds (2 * (1 : ℝ) ^ 2 / (1 + 1) ^ 2)) at ratio
  convert ratio using 1
  · funext b
    rw [four_slot_gap_ratio, div_pow, div_pow]
    ring
  · norm_num

end KAM.WriteShadowTangent
