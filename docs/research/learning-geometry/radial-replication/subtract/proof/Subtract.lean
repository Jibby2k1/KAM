import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Module
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A fixed attention row. The current value is x and the mean over earlier
values, with their original conditional weights, is y.
-/
namespace Subtract
noncomputable section

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

def mix (p : ℝ) (x y : V) : V := p • x + (1 - p) • y
def eff (w c : ℝ) : ℝ := w + c * (1 - w)
def gate (w c : ℝ) (x y : V) : V :=
  mix w x y + c • (x - mix w x y)
def bounded (w c : ℝ) (x y : V) : V := mix (max 0 (eff w c)) x y

variable (w c : ℝ) (x y : V)

theorem effective : gate w c x y = mix (eff w c) x y := by
  unfold gate mix eff
  module

theorem earlier : 1 - eff w c = (1 - c) * (1 - w) := by
  unfold eff
  ring

theorem negative_iff (hc : c < 1) :
    eff w c < 0 ↔ w < -c / (1 - c) := by
  rw [lt_div_iff₀ (sub_pos.mpr hc)]
  unfold eff
  constructor <;> intro h <;> linarith

theorem suppression (hw : w < 1) (hc : c < 0) : eff w c < w := by
  unfold eff
  linarith [mul_neg_of_neg_of_pos hc (sub_pos.mpr hw)]

theorem normalized (hw : w ≤ 1) (hc : c ≤ 1) :
    0 ≤ max 0 (eff w c) ∧ max 0 (eff w c) ≤ 1 := by
  refine ⟨le_max_left _ _, max_le zero_le_one ?_⟩
  rw [← sub_nonneg, earlier]
  exact mul_nonneg (sub_nonneg.mpr hc) (sub_nonneg.mpr hw)

theorem lone : gate 1 c x y = x ∧ bounded 1 c x y = x := by
  rw [effective]
  simp [mix, bounded, eff]

theorem inactive (h : 0 ≤ eff w c) : bounded w c x y = gate w c x y := by
  rw [effective]
  unfold bounded
  rw [max_eq_right h]

theorem active (h : eff w c < 0) : bounded w c x y = y := by
  unfold bounded
  rw [max_eq_left h.le]
  simp [mix]

theorem direction :
    bounded w c x y - gate w c x y = max 0 (-eff w c) • (x - y) := by
  by_cases h : eff w c < 0
  · rw [active w c x y h, effective, max_eq_right (neg_nonneg.mpr h.le)]
    unfold mix
    module
  · rw [inactive w c x y (le_of_not_gt h), sub_self,
        max_eq_left (neg_nonpos.mpr (le_of_not_gt h)), zero_smul]

theorem displacement :
    ‖bounded w c x y - gate w c x y‖ = max 0 (-eff w c) * ‖x - y‖ := by
  rw [direction, norm_smul, Real.norm_of_nonneg (le_max_left _ _)]

theorem detectable :
    bounded w c x y ≠ gate w c x y ↔ eff w c < 0 ∧ x ≠ y := by
  constructor
  · intro h
    refine ⟨lt_of_not_ge (fun he => h (inactive w c x y he)), ?_⟩
    intro he
    apply h
    apply sub_eq_zero.mp
    rw [direction, he, sub_self, smul_zero]
  · rintro ⟨hn, hxy⟩ he
    have hh := displacement w c x y
    rw [he, sub_self, norm_zero, max_eq_right (neg_nonneg.mpr hn.le)] at hh
    exact (mul_pos (neg_pos.mpr hn) (norm_pos_iff.mpr (sub_ne_zero.mpr hxy))).ne hh

/-- The clamp minimizes displacement among nonnegative current weights
holding the earlier conditional distribution fixed. -/
theorem nearest (p : ℝ) (hp : 0 ≤ p) :
    ‖bounded w c x y - gate w c x y‖ ≤ ‖mix p x y - gate w c x y‖ := by
  have h : mix p x y - gate w c x y = (p - eff w c) • (x - y) := by
    rw [effective]
    unfold mix
    module
  rw [displacement, h, norm_smul, Real.norm_eq_abs]
  apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
  exact max_le (abs_nonneg _) (le_trans (by linarith : -eff w c ≤ p - eff w c) (le_abs_self _))

/-- A logit shift multiplies the current odds by a fixed positive factor.
Its effective weight is strictly positive on interior rows. -/
def shifted (w r : ℝ) : ℝ := r * w / (r * w + (1 - w))

theorem shift_positive (r : ℝ) (hr : 0 < r) (hw : 0 < w) (hw' : w < 1) :
    0 < shifted w r := by
  exact div_pos (mul_pos hr hw) (add_pos (mul_pos hr hw) (sub_pos.mpr hw'))

theorem shift_separation (r : ℝ) (hr : 0 < r) (hw : 0 < w) (hw' : w < 1)
    (hn : eff w c < 0) (hxy : x ≠ y) :
    ‖bounded w c x y - gate w c x y‖ < ‖mix (shifted w r) x y - gate w c x y‖ := by
  have h : mix (shifted w r) x y - gate w c x y =
      (shifted w r - eff w c) • (x - y) := by
    rw [effective]
    unfold mix
    module
  rw [displacement, h, norm_smul, Real.norm_eq_abs, max_eq_right (neg_nonneg.mpr hn.le)]
  apply mul_lt_mul_of_pos_right _ (norm_pos_iff.mpr (sub_ne_zero.mpr hxy))
  exact lt_of_lt_of_le (by linarith [shift_positive w r hr hw hw']) (le_abs_self _)

end
end Subtract
#print axioms Subtract.effective
#print axioms Subtract.earlier
#print axioms Subtract.negative_iff
#print axioms Subtract.suppression
#print axioms Subtract.normalized
#print axioms Subtract.lone
#print axioms Subtract.inactive
#print axioms Subtract.active
#print axioms Subtract.direction
#print axioms Subtract.displacement
#print axioms Subtract.detectable
#print axioms Subtract.nearest
#print axioms Subtract.shift_positive
#print axioms Subtract.shift_separation
