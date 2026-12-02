import FactorialStateProjection

/-!
One coordinate of a four-view state. The gain equals the inverse RMS for
that view, combined with any fixed output-channel scale. Treating gains
as variables separates edit geometry from how the gains were computed.
-/

namespace KAM.NormalizationFactorial

open FactorialStateProjection

noncomputable section

def scaled (x : Views) (gain : ℝ) : Views :=
  ⟨gain * x.v00, gain * x.v01, gain * x.v10, gain * x.v11⟩

def multiplyViews (x g : Views) : Views :=
  ⟨x.v00 * g.v00, x.v01 * g.v01, x.v10 * g.v10, x.v11 * g.v11⟩

def subtractViews (x g : Views) : Views :=
  ⟨x.v00 - g.v00, x.v01 - g.v01, x.v10 - g.v10, x.v11 - g.v11⟩

theorem constant_gain_scales_interaction (x : Views) (gain : ℝ) :
    interaction (scaled x gain) = gain * interaction x := by
  simp only [scaled, interaction]
  ring

theorem removal_commutes_with_constant_gain (x : Views) (gain : ℝ) :
    removeInteraction (scaled x gain) = scaled (removeInteraction x) gain := by
  rw [explicit_symmetric_removal (scaled x gain), explicit_symmetric_removal x,
      constant_gain_scales_interaction]
  ext <;> simp only [scaled] <;> ring

theorem post_normalization_removal_zero (x gains : Views) :
    interaction (removeInteraction (multiplyViews x gains)) = 0 :=
  (replacement_preserves_marginals (multiplyViews x gains) 0).2.2.2

theorem pre_normalization_frozen_gain_interaction (x gains : Views) :
    interaction (multiplyViews (removeInteraction x) gains) =
      interaction (multiplyViews x gains) - intercept gains * interaction x := by
  rw [explicit_symmetric_removal]
  simp only [multiplyViews, interaction, intercept]
  ring

theorem exact_gain_recomputation_decomposition (x oldGains newGains : Views) :
    interaction (multiplyViews (removeInteraction x) newGains) =
      interaction (multiplyViews x oldGains) - intercept oldGains * interaction x +
        interaction (multiplyViews (removeInteraction x) (subtractViews newGains oldGains)) := by
  rw [← pre_normalization_frozen_gain_interaction]
  simp only [multiplyViews, subtractViews, interaction]
  ring

def constantAcrossViews (g : Views) : Prop :=
  g.v00 = g.v01 ∧ g.v00 = g.v10 ∧ g.v00 = g.v11

/-- No nonconstant gain schedule can preserve additivity after projection
on every input. Three fixed additive fixtures are sufficient to certify this. -/
theorem all_projected_inputs_stay_additive_iff_constant (g : Views) :
    (∀ x : Views, interaction (multiplyViews (removeInteraction x) g) = 0) ↔
      constantAcrossViews g := by
  constructor
  · intro h
    have h0 := h ⟨1, 1, 1, 1⟩
    have h1 := h ⟨-1, -1, 1, 1⟩
    have h2 := h ⟨-1, 1, -1, 1⟩
    rw [explicit_symmetric_removal] at h0 h1 h2
    norm_num [interaction, multiplyViews] at h0 h1 h2
    exact ⟨by linarith, by linarith, by linarith⟩
  · intro h x
    obtain ⟨h01, h10, h11⟩ := h
    have equal : multiplyViews (removeInteraction x) g =
        scaled (removeInteraction x) g.v00 := by
      ext <;> simp only [multiplyViews, scaled, ← h01, ← h10, ← h11] <;> ring
    have zero : interaction (removeInteraction x) = 0 :=
      (replacement_preserves_marginals x 0).2.2.2
    rw [equal, constant_gain_scales_interaction, zero, mul_zero]

/-- Unit RMS normalization in one nonzero real coordinate with epsilon zero. -/
def normalizedScalar (x : ℝ) : ℝ := x / |x|

def normalizedScalarViews (x : Views) : Views :=
  ⟨normalizedScalar x.v00, normalizedScalar x.v01,
    normalizedScalar x.v10, normalizedScalar x.v11⟩

theorem actual_scalar_rms_can_create_interaction :
    let x : Views := ⟨-1, 1, 1, 3⟩
    interaction x = 0 ∧ interaction (normalizedScalarViews x) = -1 / 2 := by
  norm_num [interaction, normalizedScalarViews, normalizedScalar]

end

end KAM.NormalizationFactorial
