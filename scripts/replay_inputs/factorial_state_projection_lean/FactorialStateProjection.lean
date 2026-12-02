import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A four-view factorial comparison represented in one fixed state coordinate.
The edit acts separately at each coordinate. Exact real arithmetic here
precedes any BF16 cast or continuation through the model.
-/

namespace KAM.FactorialStateProjection

noncomputable section

@[ext] structure Views where
  v00 : ℝ
  v01 : ℝ
  v10 : ℝ
  v11 : ℝ

def intercept (x : Views) : ℝ := (x.v00 + x.v01 + x.v10 + x.v11) / 4

def first (x : Views) : ℝ := (-x.v00 - x.v01 + x.v10 + x.v11) / 4

def second (x : Views) : ℝ := (-x.v00 + x.v01 - x.v10 + x.v11) / 4

def interaction (x : Views) : ℝ := (x.v00 - x.v01 - x.v10 + x.v11) / 4

def ofCoefficients (a b c d : ℝ) : Views :=
  ⟨a - b - c + d, a - b + c - d, a + b - c - d, a + b + c + d⟩

def squaredDistance (x y : Views) : ℝ :=
  (x.v00 - y.v00)^2 + (x.v01 - y.v01)^2 + (x.v10 - y.v10)^2 + (x.v11 - y.v11)^2

def replaceInteraction (x : Views) (d : ℝ) : Views :=
  ofCoefficients (intercept x) (first x) (second x) d

def removeInteraction (x : Views) : Views := replaceInteraction x 0

def editLastOnly (x : Views) : Views :=
  ⟨x.v00, x.v01, x.v10, x.v11 - 4 * interaction x⟩

theorem reconstruct (x : Views) :
    ofCoefficients (intercept x) (first x) (second x) (interaction x) = x := by
  ext <;> simp only [ofCoefficients, intercept, first, second, interaction] <;> ring

theorem coefficients_recover (a b c d : ℝ) :
    intercept (ofCoefficients a b c d) = a ∧
    first (ofCoefficients a b c d) = b ∧
    second (ofCoefficients a b c d) = c ∧
    interaction (ofCoefficients a b c d) = d := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp only [ofCoefficients, intercept, first, second, interaction] <;> ring

theorem distance_in_coefficients (x y : Views) :
    squaredDistance x y = 4 * ((intercept x - intercept y)^2 +
      (first x - first y)^2 + (second x - second y)^2 +
      (interaction x - interaction y)^2) := by
  simp only [squaredDistance, intercept, first, second, interaction]
  ring

theorem zero_distance_iff (x y : Views) : squaredDistance x y = 0 ↔ x = y := by
  constructor
  · intro h
    have h00 : x.v00 = y.v00 := by
      unfold squaredDistance at h
      nlinarith [sq_nonneg (x.v01 - y.v01), sq_nonneg (x.v10 - y.v10),
        sq_nonneg (x.v11 - y.v11), sq_nonneg (x.v00 - y.v00)]
    have h01 : x.v01 = y.v01 := by
      unfold squaredDistance at h
      nlinarith [sq_nonneg (x.v00 - y.v00), sq_nonneg (x.v10 - y.v10),
        sq_nonneg (x.v11 - y.v11), sq_nonneg (x.v01 - y.v01)]
    have h10 : x.v10 = y.v10 := by
      unfold squaredDistance at h
      nlinarith [sq_nonneg (x.v00 - y.v00), sq_nonneg (x.v01 - y.v01),
        sq_nonneg (x.v11 - y.v11), sq_nonneg (x.v10 - y.v10)]
    have h11 : x.v11 = y.v11 := by
      unfold squaredDistance at h
      nlinarith [sq_nonneg (x.v00 - y.v00), sq_nonneg (x.v01 - y.v01),
        sq_nonneg (x.v10 - y.v10), sq_nonneg (x.v11 - y.v11)]
    cases x
    cases y
    congr 1
  · rintro rfl
    simp [squaredDistance]

theorem replacement_preserves_marginals (x : Views) (d : ℝ) :
    intercept (replaceInteraction x d) = intercept x ∧
    first (replaceInteraction x d) = first x ∧
    second (replaceInteraction x d) = second x ∧
    interaction (replaceInteraction x d) = d :=
  coefficients_recover (intercept x) (first x) (second x) d

theorem replacement_pythagoras (x y : Views) (d : ℝ) (target : interaction y = d) :
    squaredDistance x y = 4 * (interaction x - d)^2 +
      squaredDistance (replaceInteraction x d) y := by
  obtain ⟨ha, hb, hc, hd⟩ := replacement_preserves_marginals x d
  rw [distance_in_coefficients x y, distance_in_coefficients (replaceInteraction x d) y,
    ha, hb, hc, hd, target]
  ring

theorem unique_closest_at_interaction (x y : Views) (d : ℝ) (target : interaction y = d) :
    4 * (interaction x - d)^2 ≤ squaredDistance x y ∧
      (4 * (interaction x - d)^2 = squaredDistance x y ↔ y = replaceInteraction x d) := by
  rw [replacement_pythagoras x y d target]
  constructor
  · have nonneg : 0 ≤ squaredDistance (replaceInteraction x d) y := by
      unfold squaredDistance
      positivity
    linarith
  · constructor
    · intro h
      have hz : squaredDistance (replaceInteraction x d) y = 0 := by linarith
      exact ((zero_distance_iff _ _).mp hz).symm
    · rintro rfl
      simp [squaredDistance]

theorem explicit_symmetric_removal (x : Views) :
    removeInteraction x =
      ⟨x.v00 - interaction x, x.v01 + interaction x,
        x.v10 + interaction x, x.v11 - interaction x⟩ := by
  ext <;>
    simp only [removeInteraction, replaceInteraction, ofCoefficients, intercept, first, second, interaction] <;> ring

theorem removal_is_idempotent (x : Views) :
    removeInteraction (removeInteraction x) = removeInteraction x := by
  obtain ⟨ha, hb, hc, _⟩ := replacement_preserves_marginals x 0
  change ofCoefficients (intercept (replaceInteraction x 0)) (first (replaceInteraction x 0))
    (second (replaceInteraction x 0)) 0 = ofCoefficients (intercept x) (first x) (second x) 0
  rw [ha, hb, hc]

theorem single_corner_removal_moves_main_effects (x : Views) :
    intercept (editLastOnly x) = intercept x - interaction x ∧
    first (editLastOnly x) = first x - interaction x ∧
    second (editLastOnly x) = second x - interaction x ∧
    interaction (editLastOnly x) = 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp only [editLastOnly, intercept, first, second, interaction] <;> ring

theorem single_corner_cost_ratio (x : Views) :
    squaredDistance x (editLastOnly x) = 4 * squaredDistance x (removeInteraction x) := by
  rw [explicit_symmetric_removal]
  simp only [squaredDistance, editLastOnly]
  ring


theorem replacement_cost (x : Views) (d : ℝ) :
    squaredDistance x (replaceInteraction x d) = 4 * (interaction x - d)^2 := by
  have target := (replacement_preserves_marginals x d).2.2.2
  rw [replacement_pythagoras x (replaceInteraction x d) d target]
  simp [squaredDistance]

/-- On two adjacent hidden coordinates subtract the ninety-degree rotation
of the original interaction. The edit is orthogonal to that interaction. -/
def rotateSham (x y : Views) : Views × Views :=
  (replaceInteraction x (interaction x + interaction y),
    replaceInteraction y (interaction y - interaction x))

theorem rotated_sham_matches_edit_cost (x y : Views) :
    squaredDistance x (rotateSham x y).1 + squaredDistance y (rotateSham x y).2 =
    squaredDistance x (removeInteraction x) + squaredDistance y (removeInteraction y) := by
  simp only [rotateSham, removeInteraction, replacement_cost]
  ring

theorem rotated_sham_preserves_original_direction (x y : Views) :
    interaction (rotateSham x y).1 * interaction x +
        interaction (rotateSham x y).2 * interaction y =
      interaction x ^ 2 + interaction y ^ 2 := by
  simp only [rotateSham]
  rw [(replacement_preserves_marginals x (interaction x + interaction y)).2.2.2,
      (replacement_preserves_marginals y (interaction y - interaction x)).2.2.2]
  ring

theorem rounding_residual_bound (x y : Views)
    (e00 e01 e10 e11 : ℝ)
    (h00 : |x.v00 - y.v00| ≤ e00) (h01 : |x.v01 - y.v01| ≤ e01)
    (h10 : |x.v10 - y.v10| ≤ e10) (h11 : |x.v11 - y.v11| ≤ e11) :
    |interaction x - interaction y| ≤ (e00 + e01 + e10 + e11) / 4 := by
  have h : interaction x - interaction y =
      ((x.v00 - y.v00) + -(x.v01 - y.v01) + -(x.v10 - y.v10) + (x.v11 - y.v11)) / 4 := by
    unfold interaction
    ring
  rw [h, abs_div, abs_of_pos (show (0 : ℝ) < 4 by norm_num)]
  apply (div_le_div_iff_of_pos_right (show (0 : ℝ) < 4 by norm_num)).2
  have h1 := abs_add_le (x.v00 - y.v00) (-(x.v01 - y.v01))
  have h2 := abs_add_le (x.v00 - y.v00 + -(x.v01 - y.v01)) (-(x.v10 - y.v10))
  have h3 := abs_add_le (x.v00 - y.v00 + -(x.v01 - y.v01) + -(x.v10 - y.v10)) (x.v11 - y.v11)
  simp only [abs_neg] at h1 h2
  linarith

end

end KAM.FactorialStateProjection
