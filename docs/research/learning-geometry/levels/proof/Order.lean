import Row
open Finset Real
noncomputable section
namespace Hinge

theorem tanh_range (t : ℝ) : |tanh t| < 1 := by
  have hp := exp_pos t
  have hn := exp_pos (-t)
  have hs : 0 < (exp t + exp (-t)) / 2 := by linarith
  rw [tanh_eq_sinh_div_cosh, sinh_eq, cosh_eq, abs_lt, lt_div_iff₀ hs, div_lt_iff₀ hs]
  constructor <;> linarith

theorem hinge_increment {x y : ℝ} (h : x ≤ y) :
    0 ≤ pos y - pos x ∧ pos y - pos x ≤ y-x := by
  constructor
  · exact sub_nonneg.mpr (max_le_max h le_rfl)
  · rcases le_total 0 x with hx|hx
    · rw [pos, pos, max_eq_left (hx.trans h), max_eq_left hx]
    · rw [pos, pos, max_eq_right hx, sub_zero]
      exact max_le (by linarith) (sub_nonneg.mpr h)

theorem residual_increment {μ b x y : ℝ} (hb : 0 ≤ b ∧ b ≤ 1) (h : x ≤ y) :
    |residual μ b y - residual μ b x| ≤ y-x := by
  obtain ⟨hl,hu⟩ := hinge_increment (show x - μ ≤ y - μ by linarith)
  have lo := mul_nonneg hb.1 (sub_nonneg.mpr h)
  have hi := mul_le_mul_of_nonneg_right hb.2 (sub_nonneg.mpr h)
  rw [residual, residual, abs_le]
  constructor <;> linarith

variable {I : Type} [Fintype I] [Nonempty I] {z : I → ℝ} {i j : I}

theorem distortion (τ a : ℝ) (h : z i ≤ z j) :
    |(edit τ a z j - edit τ a z i) - (z j - z i)| ≤ |a| * (z j - z i) := by
  have he : edit τ a z j - edit τ a z i - (z j - z i) =
      a * (residual (center z) (slope τ z) (z j) - residual (center z) (slope τ z) (z i)) := by
    unfold edit output
    ring
  rw [he, abs_mul]
  exact mul_le_mul_of_nonneg_left (residual_increment (slope_range τ z) h) (abs_nonneg _)

theorem order_same (τ : ℝ) {a : ℝ} (ha : |a| < 1) (h : z i < z j) :
    edit τ a z i < edit τ a z j := by
  have hi := (abs_le.mp (distortion τ a h.le)).1
  have hc := mul_lt_mul_of_pos_right ha (sub_pos.mpr h)
  linarith

omit [Nonempty I] [Fintype I] in
theorem output_tie {x y : ℝ} (h : x = y) (μ b a : ℝ) :
    output μ b a x = output μ b a y := by rw [h]

theorem attention_order (τ t : ℝ) :
    weight (edit τ (tanh t) z) i < weight (edit τ (tanh t) z) j ↔ z i < z j := by
  rw [weight, weight, div_lt_div_iff_of_pos_right (partition_pos _), exp_lt_exp]
  constructor
  · intro he
    by_contra! h
    rcases h.eq_or_lt with eq|lt
    · exact he.ne (output_tie eq.symm _ _ _)
    · exact he.not_ge (order_same τ (tanh_range t) lt).le
  · exact order_same τ (tanh_range t)

#print axioms tanh_range
#print axioms hinge_increment
#print axioms residual_increment
#print axioms distortion
#print axioms order_same
#print axioms output_tie
#print axioms attention_order

end Hinge
