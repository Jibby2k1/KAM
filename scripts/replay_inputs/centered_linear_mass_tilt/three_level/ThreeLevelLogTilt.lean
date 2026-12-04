import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! A nonzero positive-factor log tilt of a scalar feature cannot
    be affine on three distinct feature levels. -/

namespace KAM.ThreeLevelLogTilt

noncomputable def leftWeight (x y z : ℝ) : ℝ := (z - y) / (z - x)
noncomputable def rightWeight (x y z : ℝ) : ℝ := (y - x) / (z - x)

noncomputable def chordGap (f : ℝ → ℝ) (x y z : ℝ) : ℝ :=
  f y - (leftWeight x y z * f x + rightWeight x y z * f z)

noncomputable def massFactor (β μ t : ℝ) : ℝ := 1 + β * (t - μ)
noncomputable def logTilt (β μ t : ℝ) : ℝ := Real.log (massFactor β μ t)

theorem chord_weights {x y z : ℝ} (hxy : x < y) (hyz : y < z) :
    0 < leftWeight x y z ∧ 0 < rightWeight x y z ∧
    leftWeight x y z + rightWeight x y z = 1 ∧
    leftWeight x y z * x + rightWeight x y z * z = y := by
  have span : 0 < z - x := sub_pos.mpr (lt_trans hxy hyz)
  refine ⟨div_pos (sub_pos.mpr hyz) span, div_pos (sub_pos.mpr hxy) span, ?_, ?_⟩
  · unfold leftWeight rightWeight
    field_simp [span.ne']
    ring
  · unfold leftWeight rightWeight
    field_simp [span.ne']
    ring

theorem affine_chord {x y z : ℝ} (hxy : x < y) (hyz : y < z) (a b : ℝ) :
    leftWeight x y z * (a * x + b) + rightWeight x y z * (a * z + b) = a * y + b := by
  obtain ⟨_, _, total, coordinate⟩ := chord_weights hxy hyz
  calc
    _ = a * (leftWeight x y z * x + rightWeight x y z * z) +
          (leftWeight x y z + rightWeight x y z) * b := by ring
    _ = _ := by rw [total, coordinate, one_mul]

/-- Strict log Jensen on the positive affine mass factors. The sign of
    beta does not matter, provided it is nonzero. -/
theorem log_tilt_strict_chord {β μ x y z : ℝ} (hβ : β ≠ 0)
    (hxy : x < y) (hyz : y < z) (hx : 0 < massFactor β μ x) (hz : 0 < massFactor β μ z) :
    0 < chordGap (logTilt β μ) x y z := by
  obtain ⟨leftPos, rightPos, total, coordinate⟩ := chord_weights hxy hyz
  have distinct : massFactor β μ x ≠ massFactor β μ z := by
    intro equal
    have canceled : β * (x - z) = 0 := by
      unfold massFactor at equal
      nlinarith only [equal]
    exact (mul_ne_zero hβ (sub_ne_zero.mpr (lt_trans hxy hyz).ne)) canceled
  have middle :
      leftWeight x y z * massFactor β μ x + rightWeight x y z * massFactor β μ z =
        massFactor β μ y := by
    unfold massFactor
    calc
      _ = β * (leftWeight x y z * x + rightWeight x y z * z) +
            (leftWeight x y z + rightWeight x y z) * (1 - β * μ) := by ring
      _ = _ := by rw [total, coordinate, one_mul]; ring
  have strict := strictConcaveOn_log_Ioi.2 hx hz distinct leftPos rightPos total
  change leftWeight x y z * Real.log (massFactor β μ x) +
      rightWeight x y z * Real.log (massFactor β μ z) <
        Real.log (leftWeight x y z * massFactor β μ x + rightWeight x y z * massFactor β μ z) at strict
  rw [middle] at strict
  exact sub_pos.mpr strict

theorem three_levels_no_affine_log_tilt {β μ x y z : ℝ} (hβ : β ≠ 0)
    (hxy : x < y) (hyz : y < z) (hx : 0 < massFactor β μ x) (hz : 0 < massFactor β μ z) :
    ¬ ∃ a b : ℝ, logTilt β μ x = a * x + b ∧ logTilt β μ y = a * y + b ∧ logTilt β μ z = a * z + b := by
  rintro ⟨a, b, left, mid, right⟩
  have gap := log_tilt_strict_chord hβ hxy hyz hx hz
  rw [chordGap, left, mid, right, affine_chord hxy hyz a b, sub_self] at gap
  exact (lt_irrefl 0) gap

theorem finite_bank_not_affine {I : Type*} (bank : Finset I) (g : I → ℝ) {β μ : ℝ} (hβ : β ≠ 0)
    (positive : ∀ i ∈ bank, 0 < massFactor β μ (g i))
    {i j k : I} (hi : i ∈ bank) (hj : j ∈ bank) (hk : k ∈ bank) (hij : g i < g j) (hjk : g j < g k) :
    ¬ ∃ a b : ℝ, ∀ u ∈ bank, logTilt β μ (g u) = a * g u + b := by
  rintro ⟨a, b, affine⟩
  exact three_levels_no_affine_log_tilt hβ hij hjk (positive i hi) (positive k hk)
    ⟨a, b, affine i hi, affine j hj, affine k hk⟩

/-- If all three score residuals have absolute value at most eps,
    then eps is at least half the unchanged chord gap. -/
theorem affine_error_lower (f : ℝ → ℝ) {x y z eps : ℝ} (hxy : x < y) (hyz : y < z) (a b : ℝ)
    (hx : |f x - (a * x + b)| ≤ eps) (hy : |f y - (a * y + b)| ≤ eps)
    (hz : |f z - (a * z + b)| ≤ eps) :
    chordGap f x y z / 2 ≤ eps := by
  obtain ⟨leftPos, rightPos, total, _⟩ := chord_weights hxy hyz
  have weightedLow :
      leftWeight x y z * (-eps) + rightWeight x y z * (-eps) ≤
        leftWeight x y z * (f x - (a * x + b)) + rightWeight x y z * (f z - (a * z + b)) :=
    add_le_add (mul_le_mul_of_nonneg_left (abs_le.mp hx).1 leftPos.le)
      (mul_le_mul_of_nonneg_left (abs_le.mp hz).1 rightPos.le)
  have hgap : chordGap f x y z ≤ 2 * eps := calc
    _ = (f y - (a * y + b)) -
          (leftWeight x y z * (f x - (a * x + b)) + rightWeight x y z * (f z - (a * z + b))) := by
      rw [chordGap, ← affine_chord hxy hyz a b]
      ring
    _ ≤ eps - (leftWeight x y z * (-eps) + rightWeight x y z * (-eps)) :=
      sub_le_sub (abs_le.mp hy).2 weightedLow
    _ = _ := by rw [← add_mul, total, one_mul]; ring
  linarith only [hgap]

/-- Raise the endpoint chord by half the positive gap. This splits the
    minimax error equally between the middle and the two ends. -/
theorem affine_error_attained (f : ℝ → ℝ) {x y z : ℝ} (hxy : x < y) (hyz : y < z)
    (hgap : 0 ≤ chordGap f x y z) :
    ∃ a b : ℝ, |f x - (a * x + b)| = chordGap f x y z / 2 ∧
      |f y - (a * y + b)| = chordGap f x y z / 2 ∧
      |f z - (a * z + b)| = chordGap f x y z / 2 := by
  let a := (f z - f x) / (z - x)
  let b := f x - a * x + chordGap f x y z / 2
  have atX : a * x + b = f x + chordGap f x y z / 2 := by
    dsimp only [b]
    ring
  have slope : a * (z - x) = f z - f x :=
    div_mul_cancel₀ _ (sub_ne_zero.mpr (lt_trans hxy hyz).ne')
  have atZ : a * z + b = f z + chordGap f x y z / 2 := by
    linarith only [atX, slope, mul_sub a z x]
  have atY : a * y + b = f y - chordGap f x y z / 2 := by
    obtain ⟨_, _, total, _⟩ := chord_weights hxy hyz
    calc
      _ = leftWeight x y z * (a * x + b) + rightWeight x y z * (a * z + b) :=
        (affine_chord hxy hyz a b).symm
      _ = leftWeight x y z * f x + rightWeight x y z * f z +
            (leftWeight x y z + rightWeight x y z) * (chordGap f x y z / 2) := by
        rw [atX, atZ]
        ring
      _ = _ := by rw [total, one_mul]; unfold chordGap; ring
  have hg : 0 ≤ chordGap f x y z / 2 := div_nonneg hgap (by norm_num)
  refine ⟨a, b, ?_, ?_, ?_⟩
  · rw [atX, show f x - (f x + chordGap f x y z / 2) = -(chordGap f x y z / 2) by ring,
        abs_neg, abs_of_nonneg hg]
  · rw [atY, show f y - (f y - chordGap f x y z / 2) = chordGap f x y z / 2 by ring,
        abs_of_nonneg hg]
  · rw [atZ, show f z - (f z + chordGap f x y z / 2) = -(chordGap f x y z / 2) by ring,
        abs_neg, abs_of_nonneg hg]

/-- The exact uniform approximation boundary in the score span of 1 and g,
    on three ordered levels. This makes no claim about emitted value writes. -/
theorem log_tilt_approximation_iff {β μ x y z eps : ℝ} (hβ : β ≠ 0)
    (hxy : x < y) (hyz : y < z) (hx : 0 < massFactor β μ x) (hz : 0 < massFactor β μ z) :
    (∃ a b : ℝ, |logTilt β μ x - (a * x + b)| ≤ eps ∧
      |logTilt β μ y - (a * y + b)| ≤ eps ∧ |logTilt β μ z - (a * z + b)| ≤ eps) ↔
      chordGap (logTilt β μ) x y z / 2 ≤ eps := by
  constructor
  · rintro ⟨a, b, hleft, hmid, hright⟩
    exact affine_error_lower _ hxy hyz a b hleft hmid hright
  · intro bound
    have gap := (log_tilt_strict_chord hβ hxy hyz hx hz).le
    obtain ⟨a, b, atX, atY, atZ⟩ := affine_error_attained (logTilt β μ) hxy hyz gap
    exact ⟨a, b, atX.le.trans bound, atY.le.trans bound, atZ.le.trans bound⟩

theorem checked_three_level_case :
    0 < chordGap (logTilt (1 / 2) (5 / 4)) 0 1 3 := by
  apply log_tilt_strict_chord <;> norm_num [massFactor]

end KAM.ThreeLevelLogTilt

#print axioms KAM.ThreeLevelLogTilt.chord_weights
#print axioms KAM.ThreeLevelLogTilt.affine_chord
#print axioms KAM.ThreeLevelLogTilt.log_tilt_strict_chord
#print axioms KAM.ThreeLevelLogTilt.three_levels_no_affine_log_tilt
#print axioms KAM.ThreeLevelLogTilt.finite_bank_not_affine
#print axioms KAM.ThreeLevelLogTilt.affine_error_lower
#print axioms KAM.ThreeLevelLogTilt.affine_error_attained
#print axioms KAM.ThreeLevelLogTilt.log_tilt_approximation_iff
#print axioms KAM.ThreeLevelLogTilt.checked_three_level_case
