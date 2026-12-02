import SiLUBinding
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Ring

/-!
Two-coordinate dot scoring under a common basis reflection. The nonlinear
transforms match the original query and key norms independently.
-/

namespace KAM.NormMatchedSiLUBasis

noncomputable section

abbrev CoordinatePair := ℝ × ℝ

def dot (q k : CoordinatePair) : ℝ := q.1 * k.1 + q.2 * k.2

def squaredNorm (q : CoordinatePair) : ℝ := dot q q

def reflect (q : CoordinatePair) : CoordinatePair := (-q.1, q.2)

def multiply (a : ℝ) (q : CoordinatePair) : CoordinatePair := (a * q.1, a * q.2)

def matchNorm (original transformed : CoordinatePair) : CoordinatePair :=
  multiply (Real.sqrt (squaredNorm original) / Real.sqrt (squaredNorm transformed)) transformed

def blend (a x : ℝ) : ℝ := (1 - a) * x + a * SiLUBinding.silu x

def pairBlend (a : ℝ) (q : CoordinatePair) : CoordinatePair := (blend a q.1, blend a q.2)

def score (a : ℝ) (q k : CoordinatePair) : ℝ :=
  dot (matchNorm q (pairBlend a q)) (matchNorm k (pairBlend a k))

theorem reflection_dot (q k : CoordinatePair) : dot (reflect q) (reflect k) = dot q k := by
  simp only [dot, reflect]
  ring

theorem squaredNorm_nonneg (q : CoordinatePair) : 0 ≤ squaredNorm q := by
  unfold squaredNorm dot
  nlinarith [sq_nonneg q.1, sq_nonneg q.2]

theorem matchNorm_exact (q u : CoordinatePair) (positive : 0 < squaredNorm u) :
    squaredNorm (matchNorm q u) = squaredNorm q := by
  have lhs : (Real.sqrt (squaredNorm q))^2 = squaredNorm q := Real.sq_sqrt (squaredNorm_nonneg q)
  have rhs : (Real.sqrt (squaredNorm u))^2 = squaredNorm u := Real.sq_sqrt positive.le
  have d : Real.sqrt (squaredNorm u) ≠ 0 := (Real.sqrt_pos.2 positive).ne'
  calc
    _ = (Real.sqrt (squaredNorm q) / Real.sqrt (squaredNorm u))^2 * squaredNorm u := by
      simp only [matchNorm, multiply, squaredNorm, dot]
      ring
    _ = (Real.sqrt (squaredNorm q))^2 := by
      rw [div_pow]
      simpa only [rhs] using
        (div_mul_cancel₀ (Real.sqrt (squaredNorm q) ^ 2) (pow_ne_zero 2 d))
    _ = squaredNorm q := lhs

theorem coordinate_permutation (a : ℝ) (q : CoordinatePair) :
    pairBlend a (q.2, q.1) = ((pairBlend a q).2, (pairBlend a q).1) := rfl

private theorem scalar_zero (a : ℝ) : blend a 0 = 0 := by
  simp [blend, SiLUBinding.silu]

private theorem axis_square (x : ℝ) : squaredNorm (x, 0) = x^2 := by
  simp [squaredNorm, dot, pow_two]

private theorem upright_square (x : ℝ) : squaredNorm (0, x) = x^2 := by
  simp [squaredNorm, dot, pow_two]

theorem horizontal_axis_preserved (x y : ℝ) (sameSign : 0 < x*y) :
    matchNorm (x, 0) (y, 0) = (x, 0) := by
  have y0 : y ≠ 0 := by intro h; subst y; simp at sameSign
  have factor : (|x| / |y|) * y = x := by
    rcases lt_or_gt_of_ne y0 with neg | pos
    · have nx : x < 0 := by
        by_contra! h
        exact (not_lt_of_ge (mul_nonpos_of_nonneg_of_nonpos h neg.le)) sameSign
      rw [abs_of_neg nx, abs_of_neg neg, neg_div_neg_eq, div_mul_cancel₀ _ y0]
    · have px : 0 < x := by
        by_contra! h
        exact (not_lt_of_ge (mul_nonpos_of_nonpos_of_nonneg h pos.le)) sameSign
      rw [abs_of_pos px, abs_of_pos pos, div_mul_cancel₀ _ y0]
  simp [matchNorm, multiply, axis_square, Real.sqrt_sq_eq_abs, factor]

theorem vertical_axis_preserved (x y : ℝ) (sameSign : 0 < x*y) :
    matchNorm (0, x) (0, y) = (0, x) := by
  have horizontal := congrArg Prod.fst (horizontal_axis_preserved x y sameSign)
  simp [matchNorm, multiply, upright_square, axis_square] at horizontal ⊢
  exact horizontal

private theorem log_two_positive : 0 < Real.log 2 := Real.log_pos (by norm_num)

private theorem exp_probe (x : ℝ) (h : Real.exp x = 2) :
    SiLUBinding.silu x = 2*x/3 ∧
      SiLUBinding.silu (2*x) = 8*x/5 ∧
      SiLUBinding.silu (-(2*x)) = -2*x/5 := by
  have e2 : Real.exp (2*x) = 4 := by
    rw [two_mul, Real.exp_add, h]
    norm_num
  simp [SiLUBinding.silu, Real.exp_neg, h, e2, neg_mul]; ring_nf; trivial

private theorem fixture_coefficients (a : ℝ) :
    let t := Real.log 2
    blend a t = t*(1-a/3) ∧
    blend a (2*t) = t*(2-2*a/5) ∧
    blend a (-(2*t)) = t*(-2+8*a/5) := by
  dsimp only
  have h := exp_probe (Real.log 2) (Real.exp_log (by norm_num))
  obtain ⟨h1,h2,h3⟩ := h
  simp only [blend, h1, h2, h3]
  refine ⟨?_, ?_, ?_⟩ <;> ring

theorem norm_matched_blend_switch (a : ℝ) (hb : a ≤ 1) :
    let t := Real.log 2
    let q : CoordinatePair := (2*t, t)
    let k₁ : CoordinatePair := (2*t, 0)
    let k₂ : CoordinatePair := (0, 2*t)
    score a q k₂ < score a q k₁ ∧
      (score a (reflect q) (reflect k₁) < score a (reflect q) (reflect k₂) ↔ 15/19 < a) := by
  dsimp only
  set t := Real.log 2
  have ht : 0 < t := log_two_positive
  obtain ⟨p, l, n⟩ := fixture_coefficients a
  change blend a t = t*(1-a/3) at p
  change blend a (2*t) = t*(2-2*a/5) at l
  change blend a (-(2*t)) = t*(-2+8*a/5) at n
  have hp : 0 < blend a t := by rw [p]; exact mul_pos ht (by linarith)
  have hl : 0 < blend a (2*t) := by rw [l]; exact mul_pos ht (by linarith)
  have hn : blend a (-(2*t)) < 0 := by rw [n]; exact mul_neg_of_pos_of_neg ht (by linarith)
  have positive : 0 < squaredNorm (2*t,t) := by
    unfold squaredNorm dot
    positivity
  have negative : 0 < squaredNorm (-(2*t),t) := by
    unfold squaredNorm dot
    nlinarith [sq_pos_of_pos ht, sq_nonneg (2*t)]
  have transformed (z : ℝ) : 0 < squaredNorm (z,blend a t) := by
    unfold squaredNorm dot
    nlinarith [sq_pos_of_pos hp, sq_nonneg z]
  simp only [score, reflect, neg_zero, pairBlend, scalar_zero]
  rw [horizontal_axis_preserved (2*t) (blend a (2*t)) (mul_pos (by positivity) hl),
      vertical_axis_preserved (2*t) (blend a (2*t)) (mul_pos (by positivity) hl),
      horizontal_axis_preserved (-(2*t)) (blend a (-(2*t)))
        (mul_pos_of_neg_of_neg (by linarith) hn)]
  constructor
  · simp only [dot, matchNorm, multiply, mul_zero, zero_add, add_zero]
    have hp' : 0 < (Real.sqrt (squaredNorm (2*t,t)) /
        Real.sqrt (squaredNorm (blend a (2*t),blend a t))) * (2*t) :=
      mul_pos (div_pos (Real.sqrt_pos.2 positive) (Real.sqrt_pos.2 (transformed _))) (by positivity)
    rw [show (Real.sqrt (squaredNorm (2*t,t)) /
         Real.sqrt (squaredNorm (blend a (2*t),blend a t))) * blend a t * (2*t) =
        ((Real.sqrt (squaredNorm (2*t,t)) /
         Real.sqrt (squaredNorm (blend a (2*t),blend a t))) * (2*t)) * blend a t by ring]
    rw [show (Real.sqrt (squaredNorm (2*t,t)) /
         Real.sqrt (squaredNorm (blend a (2*t),blend a t))) * blend a (2*t) * (2*t) =
        ((Real.sqrt (squaredNorm (2*t,t)) /
         Real.sqrt (squaredNorm (blend a (2*t),blend a t))) * (2*t)) * blend a (2*t) by ring]
    apply mul_lt_mul_of_pos_left _ hp'
    rw [l,p]
    exact mul_lt_mul_of_pos_left (by linarith) ht
  · simp only [dot, matchNorm, multiply, mul_zero, zero_add, add_zero]
    have hpos : 0 < (Real.sqrt (squaredNorm (-(2*t),t)) /
        Real.sqrt (squaredNorm (blend a (-(2*t)),blend a t))) * (2*t) :=
      mul_pos (div_pos (Real.sqrt_pos.2 negative) (Real.sqrt_pos.2 (transformed _))) (by positivity)
    let factor := (Real.sqrt (squaredNorm (-(2*t),t)) /
        Real.sqrt (squaredNorm (blend a (-(2*t)),blend a t))) * (2*t)
    have e : ((Real.sqrt (squaredNorm (-(2*t),t)) /
        Real.sqrt (squaredNorm (blend a (-(2*t)),blend a t))) * blend a (-(2*t)) * -(2*t)) =
        factor * (-blend a (-(2*t))) := by dsimp [factor]; ring
    have f : ((Real.sqrt (squaredNorm (-(2*t),t)) /
        Real.sqrt (squaredNorm (blend a (-(2*t)),blend a t))) * blend a t * (2*t)) =
        factor * blend a t := by dsimp [factor]; ring
    rw [e, f, mul_lt_mul_left hpos, p, n, ← mul_neg]
    rw [mul_lt_mul_left ht]
    constructor <;> intro h <;> linarith

end

end KAM.NormMatchedSiLUBasis
