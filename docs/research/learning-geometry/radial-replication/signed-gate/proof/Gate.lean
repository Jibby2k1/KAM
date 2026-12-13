import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace SignedGate
noncomputable section

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

def head (x y : V) (s : ℝ) : V := x + Real.tanh s • (y - x)

theorem init (x y : V) : head x y 0 = x := by simp [head]

theorem scale_bound {s : ℝ} (hs : |s| ≤ 1) : |Real.tanh s - s| ≤ 2 * s^2 := by
  have hp := abs_le.mp (Real.abs_exp_sub_one_sub_id_le hs)
  have hm := abs_le.mp (Real.abs_exp_sub_one_sub_id_le (x := -s) (by rwa [abs_neg]))
  have hc : 1 ≤ Real.cosh s := by
    rw [Real.cosh_eq]
    linarith [Real.add_one_le_exp s, Real.add_one_le_exp (-s)]
  have hc' : Real.cosh s - 1 ≤ s^2 := by
    rw [Real.cosh_eq]
    linarith
  have hu : |Real.sinh s - s| ≤ s^2 := by
    rw [Real.sinh_eq, abs_le]
    constructor <;> linarith
  have hv : |s * (Real.cosh s - 1)| ≤ s^2 := by
    rw [abs_mul, abs_of_nonneg (sub_nonneg.mpr hc)]
    exact (mul_le_of_le_one_left (sub_nonneg.mpr hc) hs).trans hc'
  have hb : |Real.sinh s - s * Real.cosh s| ≤ 2 * s^2 := by
    rw [abs_le]
    have hu' := abs_le.mp hu
    have hv' := abs_le.mp hv
    constructor <;> linarith
  rw [Real.tanh_eq_sinh_div_cosh, div_sub' (Real.cosh_pos s).ne', mul_comm (Real.cosh s) s, abs_div,
    abs_of_pos (Real.cosh_pos s)]
  exact (div_le_self (abs_nonneg _) hc).trans hb

theorem scale_size {s : ℝ} (hs : |s| ≤ 1) : |Real.tanh s| ≤ 3 * |s| := by
  have h := abs_sub_le (Real.tanh s) s 0
  simp only [sub_zero] at h
  nlinarith [scale_bound hs, mul_le_of_le_one_right (abs_nonneg s) hs, sq_abs s]

theorem head_bound (x y : V) {s : ℝ} (hs : |s| ≤ 1) :
    ‖head x y s - head x y 0 - s • (y - x)‖ ≤ 2 * s^2 * ‖y - x‖ := by
  rw [init, head, add_sub_cancel_left, ← sub_smul, norm_smul, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_right (scale_bound hs) (norm_nonneg _)

/-- The epsilon-delta derivative in linear-remainder form. -/
def AtZero (f : ℝ → V) (v : V) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ s : ℝ, 0 < |s| → |s| < δ →
    ‖f s - f 0 - s • v‖ < ε * |s|

theorem from_quad {f : ℝ → V} {v : V} {C r : ℝ} (hC : 0 ≤ C) (hr : 0 < r)
    (h : ∀ s : ℝ, |s| ≤ r → ‖f s - f 0 - s • v‖ ≤ C * s^2) : AtZero f v := by
  intro ε he
  have hc : 0 < C+1 := by linarith
  refine ⟨min r (ε / (C+1)), lt_min hr (div_pos he hc), ?_⟩
  intro s hp hs
  have ha := (lt_div_iff₀ hc).mp (lt_min_iff.mp hs).2
  have hb : C * |s| < ε := by linarith
  apply lt_of_le_of_lt (h s (lt_min_iff.mp hs).1.le)
  rw [← sq_abs, sq, ← mul_assoc]
  exact mul_lt_mul_of_pos_right hb hp

theorem head_derivative (x y : V) : AtZero (head x y) (y - x) := by
  apply from_quad (mul_nonneg (show (0:ℝ) ≤ 2 by linarith) (norm_nonneg (y-x))) zero_lt_one
  intro s hs
  rw [mul_right_comm]
  exact head_bound x y hs

variable {L : V → ℝ} {x y : V} {g M : ℝ}

/-- Local assumption on the loss along this one head direction, in mixture coordinates. -/
def Quadratic (L : V → ℝ) (x y : V) (g M : ℝ) : Prop :=
  ∀ u : ℝ, |u| ≤ 1 → |L (x + u • (y-x)) - L x - u * g| ≤ M * u^2

theorem loss_bound (h : Quadratic L x y g M) (hm : 0 ≤ M) {s : ℝ} (hs : |s| ≤ 1/3) :
    |L (head x y s) - L x - s*g| ≤ (9*M + 2*|g|)*s^2 := by
  have ha : |s| ≤ 1 := by linarith
  have ht := scale_size ha
  have hq := h (Real.tanh s) (by linarith)
  have h1 : Real.tanh s ^ 2 ≤ 9 * s ^ 2 := by
    have hu := pow_le_pow_left₀ (abs_nonneg _) ht 2
    rw [sq_abs, mul_pow, sq_abs] at hu
    linarith
  have h2 := mul_le_mul_of_nonneg_left h1 hm
  have h3 := mul_le_mul_of_nonneg_right (scale_bound ha) (abs_nonneg g)
  rw [← abs_mul] at h3
  unfold head
  rw [abs_le]
  have a := abs_le.mp hq
  have b := abs_le.mp h3
  constructor <;> linarith

theorem loss_derivative (h : Quadratic L x y g M) (hm : 0 ≤ M) :
    AtZero (fun s => L (head x y s)) g := by
  apply from_quad (show 0 ≤ 9*M + 2*|g| by linarith [abs_nonneg g])
    (show (0:ℝ) < 1/3 by linarith)
  intro s hs
  rw [init, smul_eq_mul, Real.norm_eq_abs]
  exact loss_bound h hm hs

theorem linear_readout (A : V →ₗ[ℝ] ℝ) (x y : V) :
    AtZero (fun s => A (head x y s)) (A (y - x)) := by
  apply loss_derivative (M := 0) _ le_rfl
  intro u _
  simp [smul_eq_mul]

theorem strict_descent (h : Quadratic L x y g M) (hm : 0 ≤ M) (hg : g ≠ 0)
    {η : ℝ} (he : 0 < η) (hs : |-(η*g)| ≤ 1/3) (hc : (9*M + 2*|g|)*η < 1) :
    L (head x y (-(η*g))) < L x := by
  have ha := (abs_le.mp (loss_bound h hm hs)).2
  have hb := mul_lt_mul_of_pos_right hc (mul_pos he (sq_pos_of_ne_zero hg))
  linarith

end
end SignedGate

#print axioms SignedGate.init
#print axioms SignedGate.scale_bound
#print axioms SignedGate.scale_size
#print axioms SignedGate.head_bound
#print axioms SignedGate.from_quad
#print axioms SignedGate.head_derivative
#print axioms SignedGate.loss_bound
#print axioms SignedGate.loss_derivative
#print axioms SignedGate.strict_descent
#print axioms SignedGate.linear_readout
