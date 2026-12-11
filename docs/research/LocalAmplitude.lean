import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace LocalAmplitude

/-- Sum of two independent quadratic loss surrogates with common curvature. -/
noncomputable def pairLoss (g h b a c : ℝ) : ℝ :=
  g*a + b*a^2/2 + h*c + b*c^2/2

theorem shared_gap (g h b a : ℝ) (hb : b ≠ 0) :
    pairLoss g h b a a - pairLoss g h b (-(g+h)/(2*b)) (-(g+h)/(2*b)) =
      b*(a+(g+h)/(2*b))^2 := by
  unfold pairLoss
  field_simp
  ring

theorem local_gap (g h b a c : ℝ) (hb : b ≠ 0) :
    pairLoss g h b a c - pairLoss g h b (-g/b) (-h/b) =
      b*((a+g/b)^2+(c+h/b)^2)/2 := by
  unfold pairLoss
  field_simp
  ring

theorem locality_gain (g h b : ℝ) (hb : b ≠ 0) :
    pairLoss g h b (-(g+h)/(2*b)) (-(g+h)/(2*b))
      - pairLoss g h b (-g/b) (-h/b) = (g-h)^2/(4*b) := by
  unfold pairLoss
  field_simp
  ring

theorem opposite_slopes (g b : ℝ) (hg : g ≠ 0) (hb : 0 < b) :
    (∀ a : ℝ, pairLoss g (-g) b 0 0 ≤ pairLoss g (-g) b a a) ∧
    pairLoss g (-g) b (-g/b) (g/b) < pairLoss g (-g) b 0 0 := by
  have hh := locality_gain g (-g) b hb.ne'
  rw [add_neg_cancel] at hh
  simp only [neg_zero, zero_div, neg_div, neg_neg] at hh
  have hp : 0 < (g - -g)^2/(4*b) := by
    exact div_pos (sq_pos_of_ne_zero (by intro h; apply hg; linarith)) (by positivity)
  constructor
  · intro a
    have heq : pairLoss g (-g) b a a - pairLoss g (-g) b 0 0 = b*a^2 := by
      unfold pairLoss
      ring
    have hnon : 0 ≤ b*a^2 := mul_nonneg hb.le (sq_nonneg _)
    linarith
  · simp only [neg_div]
    exact sub_pos.mp (hh.symm ▸ hp)

#print axioms shared_gap
#print axioms local_gap
#print axioms locality_gain
#print axioms opposite_slopes
end LocalAmplitude
