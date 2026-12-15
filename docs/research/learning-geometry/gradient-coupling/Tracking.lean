import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Tracking
noncomputable def mix (a x w : ℝ) := (1-a)*x+a*w
theorem update (u v gu gv η c w : ℝ)
    (secant : gv - gu = c * (v+w-u)) :
    (u-η*gu) - (v-η*gv) = mix (η*c) (u-v) w := by
  unfold mix
  have e := congrArg (fun t : ℝ => η*t) secant
  dsimp at e
  linarith
theorem between (x w a : ℝ) (hx : x ≤ w) (lo : 0 ≤ a) (hi : a ≤ 1) :
    x ≤ mix a x w ∧ mix a x w ≤ w := by
  unfold mix
  constructor
  · nlinarith [mul_nonneg lo (sub_nonneg.mpr hx)]
  · nlinarith [mul_nonneg (sub_nonneg.mpr hi) (sub_nonneg.mpr hx)]
theorem lag (a x w v : ℝ) :
    v - mix a x w = (v-w)+(1-a)*(w-x) := by unfold mix; ring
theorem tracking (x w a : ℕ → ℝ) (h : x 0 = 0) (hw : 0 ≤ w 0)
    (mono : ∀ t, w t ≤ w (t+1)) (ha : ∀ t, 0 ≤ a t ∧ a t ≤ 1)
    (step : ∀ t, x (t+1) = mix (a t) (x t) (w t)) (n : ℕ) :
    0 ≤ x n ∧ x n ≤ w n := by
  induction n with
  | zero => rw [h]; exact ⟨le_rfl, hw⟩
  | succ n ih =>
    have e := between (x n) (w n) (a n) ih.2 (ha n).1 (ha n).2
    rw [step n]
    exact ⟨ih.1.trans e.1, e.2.trans (mono n)⟩
theorem constant (x : ℕ → ℝ) (w a : ℝ) (h : x 0 = 0)
    (step : ∀ t, x (t+1) = mix a (x t) w) (n : ℕ) :
    w - x n = (1-a)^n * w := by
  induction n with
  | zero => simp [h]
  | succ n ih =>
    rw [step n, lag a (x n) w w, ih, pow_succ]
    ring
theorem opposite (u v w : ℝ) (h : 0 ≤ u-v ∧ u-v ≤ w)
    (loss : ℝ → ℝ) (mon : Monotone loss) :
    loss v ≤ loss u ∧ loss u ≤ loss (v+w) :=
  ⟨mon (by linarith [h.1]), mon (by linarith [h.2])⟩
end Tracking
#print axioms Tracking.update
#print axioms Tracking.between
#print axioms Tracking.lag
#print axioms Tracking.tracking
#print axioms Tracking.constant
#print axioms Tracking.opposite
