import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.ChordGroupDecomposition

noncomputable section

/-- Aligned endpoint coupling average on two independently writeable groups. -/
def diagonal (f00 f11 : ℝ) : ℝ := (f00 + f11) / 2

/-- Product average on the two half-marginal endpoint laws. -/
def productCorners (f00 f01 f10 f11 : ℝ) : ℝ := (f00 + f01 + f10 + f11) / 4

/-- Anchored two-group finite difference. -/
def interaction (f00 f01 f10 f11 : ℝ) : ℝ := f00 - f01 - f10 + f11

/-- Correlating the two binary endpoint interventions contributes one quarter
    of their four-corner interaction to the diagonal average. -/
theorem coupling_correction (f00 f01 f10 f11 : ℝ) :
    diagonal f00 f11 - productCorners f00 f01 f10 f11 =
      interaction f00 f01 f10 f11 / 4 := by
  unfold diagonal productCorners interaction
  ring

/-- In a mixed view, exactly the same fixed row/group term cancels regardless
    of nonlinear dependence on the contents of either group individually. -/
theorem interaction_removes_single_group (u00 u01 u10 u11 a0 a1 b0 b1 k : ℝ) :
    interaction (u00 + a0 + b0 + k) (u01 + a0 + b1 + k)
      (u10 + a1 + b0 + k) (u11 + a1 + b1 + k) = interaction u00 u01 u10 u11 := by
  unfold interaction
  ring

/-- Finite two-group additivity is equivalent to zero interaction on every
    anchored rectangle through a fixed reference. -/
theorem anchored_interaction_zero_iff_separable {A B : Type*} (f : A → B → ℝ)
    (a0 : A) (b0 : B) :
    (∀ a b, interaction (f a0 b0) (f a0 b) (f a b0) (f a b) = 0) ↔
    ∃ (ra : A → ℝ) (rb : B → ℝ), ∀ a b, f a b = ra a + rb b := by
  constructor
  · intro h
    refine ⟨(fun a => f a b0), (fun b => f a0 b - f a0 b0), ?_⟩
    intro a b
    have hzero := h a b
    unfold interaction at hzero
    linarith
  · rintro ⟨ra, rb, h⟩ a b
    simp only [h]
    unfold interaction
    ring

/-- The ordinary diagonal data constrain none of the interaction magnitude
    without an additional bound or the off-diagonal observations. -/
theorem diagonals_allow_any_interaction (f00 f11 target : ℝ) :
    ∃ f01 f10, f01 = f10 ∧ interaction f00 f01 f10 f11 = target := by
  refine ⟨(f00 + f11 - target) / 2, (f00 + f11 - target) / 2, rfl, ?_⟩
  unfold interaction
  ring

/-- Superscripts denote endpoint-product (1) or independently centered (0)
    marginal laws, not an individual endpoint arm. Average over both orders
    for the first group. -/
def centeringA (ee ce ec cc : ℝ) : ℝ := ((ee - ce) + (ec - cc)) / 2

/-- Average over both orders for the second group. -/
def centeringB (ee ce ec cc : ℝ) : ℝ := ((ee - ec) + (ce - cc)) / 2

/-- Symmetric marginal replacements give a complete division of the joint
    endpoint-product minus independently centered difference. -/
theorem centering_total (ee ce ec cc : ℝ) :
    centeringA ee ce ec cc + centeringB ee ce ec cc = ee - cc := by
  unfold centeringA centeringB
  ring

/-- When separable, one group's marginal effect is unchanged across laws for
    the other group. Its average of both conditional effects equals either. -/
theorem centering_separable (ae ac be bc k : ℝ) :
    centeringA (ae + be + k) (ac + be + k) (ae + bc + k) (ac + bc + k) = ae - ac ∧
    centeringB (ae + be + k) (ac + be + k) (ae + bc + k) (ac + bc + k) = be - bc := by
  constructor <;> simp only [centeringA, centeringB] <;> ring

/-- The two orders of changing one group's law disagree by the same mixed
    contrast with the sign reversed for the other group. -/
theorem centering_order_sensitivity (ee ce ec cc : ℝ) :
    (ee - ce) - (ec - cc) = interaction cc ce ec ee ∧
    (ee - ce) - (ec - cc) = -((ce - cc) - (ee - ec)) := by
  constructor
  · unfold interaction
    ring
  · ring

/-- Decompose a diagonal response relative to any actual jointly centered
    stencil into endpoint interaction, two conditional centering effects,
    and the actual center's coupling correction. -/
theorem exact_diagonal_decomposition (f00 f01 f10 f11 ce ec cc actualCenter : ℝ) :
    diagonal f00 f11 - actualCenter =
      interaction f00 f01 f10 f11 / 4 +
      centeringA (productCorners f00 f01 f10 f11) ce ec cc +
      centeringB (productCorners f00 f01 f10 f11) ce ec cc + (cc - actualCenter) := by
  unfold diagonal interaction centeringA centeringB productCorners
  ring

/-- Equal four marginal-conditional effects determine the two symmetric
    contributions uniquely under a fixed complete allocation and difference. -/
theorem symmetric_centering_unique (ee ce ec cc a b : ℝ)
    (htotal : a + b = ee - cc) (hcontrast : a - b = ec - ce) :
    a = centeringA ee ce ec cc ∧ b = centeringB ee ce ec cc := by
  constructor
  · unfold centeringA
    linarith
  · unfold centeringB
    linarith

/-- A simultaneously valid absolute error epsilon on each of the four
    scores gives the exact worst-case four-epsilon interaction envelope. -/
theorem interaction_error (f00 f01 f10 f11 e00 e01 e10 e11 ε : ℝ)
    (h00 : |e00| ≤ ε) (h01 : |e01| ≤ ε) (h10 : |e10| ≤ ε) (h11 : |e11| ≤ ε) :
    |interaction (f00 + e00) (f01 + e01) (f10 + e10) (f11 + e11) -
        interaction f00 f01 f10 f11| ≤ 4 * ε := by
  rw [show interaction (f00 + e00) (f01 + e01) (f10 + e10) (f11 + e11) -
      interaction f00 f01 f10 f11 = interaction e00 e01 e10 e11 by unfold interaction; ring]
  unfold interaction
  rw [abs_le] at *
  constructor <;> linarith

theorem interaction_error_attained (ε : ℝ) (he : 0 ≤ ε) :
    |interaction ε (-ε) (-ε) ε| = 4 * ε := by
  rw [show interaction ε (-ε) (-ε) ε = 4 * ε by unfold interaction; ring, abs_of_nonneg (by linarith)]

/-- Same endpoints and exact centered score, with an entirely marginal
    or entirely joint explanation on a two-sign rectangle. -/
theorem same_diagonal_different_mechanisms :
    diagonal (1 : ℝ) 1 - 0 = 1 ∧
    interaction (1 : ℝ) 1 1 1 / 4 = 0 ∧
    interaction (1 : ℝ) (-1) (-1) 1 / 4 = 1 := by
  norm_num [diagonal, interaction]

end

end KAM.ChordGroupDecomposition
