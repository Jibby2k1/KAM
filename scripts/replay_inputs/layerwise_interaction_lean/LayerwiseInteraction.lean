import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Module.Equiv.Basic
import Mathlib.Algebra.Module.Pi
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Signed four-view contrasts in a fixed residual stream and limits on their interpretation. -/

namespace KAM.LayerwiseInteraction

open scoped BigOperators

abbrev Views (V : Type*) := Bool → Bool → V

def mapViews {V W : Type*} (f : V → W) (x : Views V) : Views W := fun a b => f (x a b)

def quartet {V : Type*} (x00 x10 x01 x11 : V) : Views V :=
  fun a b => if a then if b then x11 else x10 else if b then x01 else x00

section Linear

variable {V W : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup W] [Module ℝ W]

/-- The sign convention is `h11 + h00 − h10 − h01`. -/
def contrast : Views V →ₗ[ℝ] V where
  toFun x := (x true true + x false false) - (x true false + x false true)
  map_add' x y := by
    simp only [Pi.add_apply]
    abel
  map_smul' a x := by
    simp only [Pi.smul_apply, RingHom.id_apply, smul_sub, smul_add]

theorem contrast_commutes_with_fixed_linear_readout (readout : V →ₗ[ℝ] W) (x : Views V) :
    contrast (mapViews readout x) = readout (contrast x) := by
  change (readout (x true true) + readout (x false false)) -
    (readout (x true false) + readout (x false true)) =
      readout ((x true true + x false false) - (x true false + x false true))
  simp only [map_sub, map_add]

theorem contrast_commutes_with_shared_affine_readout (readout : V →ₗ[ℝ] W)
    (offset : W) (x : Views V) :
    contrast (mapViews (fun v => readout v + offset) x) = readout (contrast x) := by
  change (readout (x true true) + offset + (readout (x false false) + offset)) -
    (readout (x true false) + offset + (readout (x false true) + offset)) =
      readout ((x true true + x false false) - (x true false + x false true))
  simp only [map_sub, map_add]
  abel

theorem contrast_of_finite_injections (base : Views V) (inject : ℕ → Views V) (n : ℕ) :
    contrast (base + ∑ k ∈ Finset.range n, inject k) =
      contrast base + ∑ k ∈ Finset.range n, contrast (inject k) := by
  rw [map_add, map_sum]

/-- Record the observed signed contrast change at each intervening decoder boundary. -/
theorem trajectory_contrast_telescope (h : ℕ → Views V) (start n : ℕ) :
    contrast (h (start + n)) = contrast (h start) +
      ∑ k ∈ Finset.range n, contrast (h (start + k + 1) - h (start + k)) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ]
    conv_rhs => rw [← add_assoc, ← ih, map_sub]
    change contrast (h (start + n + 1)) = _
    abel

/-- An invertible common linear basis change preserves all compensated reads and exact zero contrast. -/
theorem common_basis_change (basis : V ≃ₗ[ℝ] W) (readout : V → ℝ) (x : Views V) :
    mapViews (fun w => readout (basis.symm w)) (mapViews basis x) = mapViews readout x ∧
      (contrast (mapViews basis x) = 0 ↔ contrast x = 0) := by
  constructor
  · funext a b
    simp only [mapViews, LinearEquiv.symm_apply_apply]
  · have h : contrast (mapViews basis x) = basis (contrast x) :=
      contrast_commutes_with_fixed_linear_readout basis.toLinearMap x
    rw [h]
    constructor
    · intro zero
      apply basis.injective
      simpa only [map_zero] using zero
    · intro zero
      simp only [zero, map_zero]

theorem opposite_injections_cancel (inject : Views V) :
    contrast (0 + inject) = contrast inject ∧ contrast ((0 + inject) + (-inject)) = 0 := by
  simp

end Linear

def pairedMargin {ι : Type*} (winner rival : ι) (x : ι → ℝ) : ℝ := x winner - x rival

def commonShift {ι : Type*} (offset : Views ℝ) : Views (ι → ℝ) := fun a b _ => offset a b

/-- Gauge cancellation applies to each stage increment, even with unrelated gauges at both ends. -/
theorem margin_increment_independent_stage_gauges {ι : Type*}
    (winner rival : ι) (earlier later : Views (ι → ℝ)) (offsetEarlier offsetLater : Views ℝ) :
    contrast (mapViews (pairedMargin winner rival)
      ((later + commonShift offsetLater) - (earlier + commonShift offsetEarlier))) =
      contrast (mapViews (pairedMargin winner rival) (later - earlier)) := by
  simp only [contrast, LinearMap.coe_mk, AddHom.coe_mk, mapViews, pairedMargin, commonShift,
    Pi.add_apply, Pi.sub_apply]
  ring

def jointBenefit (y : Views ℝ) : ℝ := y true true - y true false

/-- Nonzero hidden contrast can have any positive magnitude after a compensated scalar change of basis. -/
theorem same_reads_arbitrary_nonzero_hidden_magnitude (x : Views ℝ) (readout : ℝ → ℝ)
    (nonzero : contrast x ≠ 0) (m : ℝ) (positive : 0 < m) :
    ∃ y : Views ℝ, ∃ adjustedReadout : ℝ → ℝ,
      mapViews adjustedReadout y = mapViews readout x ∧ |contrast y| = m := by
  let s := m / |contrast x|
  have abs_pos : 0 < |contrast x| := abs_pos.mpr nonzero
  have hs : 0 < s := div_pos positive abs_pos
  refine ⟨s • x, (fun z => readout (z / s)), ?_, ?_⟩
  · funext a b
    simp only [mapViews, Pi.smul_apply, smul_eq_mul]
    congr 1
    field_simp [ne_of_gt hs]
  · rw [map_smul, smul_eq_mul, abs_mul, abs_of_pos hs]
    dsimp [s]
    exact div_mul_cancel₀ m (ne_of_gt abs_pos)

/-- A factorial interaction does not determine the signed gain of the second cue with the first present. -/
theorem same_factorial_contrast_allows_any_joint_benefit (interaction gain : ℝ) :
    ∃ y : Views ℝ, contrast y = interaction ∧ jointBenefit y = gain := by
  refine ⟨quartet 0 0 (gain - interaction) gain, ?_, ?_⟩
  · change (gain + 0) - (0 + (gain - interaction)) = interaction
    ring
  · change gain - 0 = gain
    exact sub_zero gain

/-- An additive hidden quartet acquires a nonzero interaction under one fixed nonlinear map. -/
theorem square_creates_interaction_from_additive_states :
    contrast (quartet (0 : ℝ) 1 1 2) = 0 ∧
      contrast (mapViews (fun z : ℝ => z^2) (quartet 0 1 1 2)) = 2 := by
  constructor <;> norm_num [contrast, mapViews, quartet]

/-- The same hidden contrast can predict gains of opposite signs even under the same square continuation. -/
theorem same_hidden_contrast_opposite_benefits_under_fixed_square :
    ∃ up down : Views ℝ,
      contrast up = 1 ∧ contrast down = 1 ∧
      jointBenefit (mapViews (fun z : ℝ => z^2) up) = 1 ∧
      jointBenefit (mapViews (fun z : ℝ => z^2) down) = -1 := by
  refine ⟨quartet 0 0 0 1, quartet (-1) (-1) (-1) 0, ?_, ?_, ?_, ?_⟩ <;>
    norm_num [contrast, mapViews, jointBenefit, quartet]

end KAM.LayerwiseInteraction
