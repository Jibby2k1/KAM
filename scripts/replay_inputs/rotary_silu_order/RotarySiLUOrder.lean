import LearningDynamics
import SiLUBinding

/-!
A rotary block receives fixed two-coordinate query and key content. Positions
enter only through their rotation angles. The score is the real inner product.
-/

namespace KAM.RotarySiLUOrder

open scoped BigOperators

abbrev Block := ℝ × ℝ

noncomputable def dot (x y : Block) : ℝ :=
  x.1 * y.1 + x.2 * y.2

noncomputable def rotate (angle : ℝ) (x : Block) : Block :=
  (x.1 * Real.cos angle - x.2 * Real.sin angle,
   x.1 * Real.sin angle + x.2 * Real.cos angle)

noncomputable def coordSiLU (x : Block) : Block :=
  (KAM.SiLUBinding.silu x.1, KAM.SiLUBinding.silu x.2)

theorem rotate_add (angle shift : ℝ) (x : Block) :
    rotate (angle + shift) x = rotate shift (rotate angle x) := by
  apply Prod.ext <;> simp only [rotate, Real.cos_add, Real.sin_add] <;> ring

theorem dot_common_rotation (angle : ℝ) (q k : Block) :
    dot (rotate angle q) (rotate angle k) = dot q k :=
  KAM.LearningDynamics.rotary_pair_common_phase q.1 q.2 k.1 k.2 angle

/-- With the query angle first, the surviving phase is query angle minus key angle. -/
theorem dot_rotary_relative_phase (q k : Block) (queryAngle keyAngle : ℝ) :
    dot (rotate queryAngle q) (rotate keyAngle k) =
      dot (rotate (queryAngle - keyAngle) q) k := by
  calc
    _ = dot (rotate keyAngle (rotate (queryAngle - keyAngle) q)) (rotate keyAngle k) := by
      rw [← rotate_add, sub_add_cancel]
    _ = _ := dot_common_rotation keyAngle _ _

/-- The two maps depend on content, with no input from the rotary angles. -/
noncomputable def preScore (queryMap keyMap : Block → Block) (q k : Block)
    (queryAngle keyAngle : ℝ) : ℝ :=
  dot (rotate queryAngle (queryMap q)) (rotate keyAngle (keyMap k))

theorem pre_score_common_shift (queryMap keyMap : Block → Block) (q k : Block)
    (queryAngle keyAngle shift : ℝ) :
    preScore queryMap keyMap q k (queryAngle + shift) (keyAngle + shift) =
      preScore queryMap keyMap q k queryAngle keyAngle := by
  simp only [preScore, rotate_add, dot_common_rotation]

theorem pre_silu_common_shift (q k : Block) (queryAngle keyAngle shift : ℝ) :
    preScore coordSiLU coordSiLU q k (queryAngle + shift) (keyAngle + shift) =
      preScore coordSiLU coordSiLU q k queryAngle keyAngle :=
  pre_score_common_shift coordSiLU coordSiLU q k queryAngle keyAngle shift

theorem pre_silu_relative_phase (q k : Block) (queryAngle keyAngle : ℝ) :
    preScore coordSiLU coordSiLU q k queryAngle keyAngle =
      dot (rotate (queryAngle - keyAngle) (coordSiLU q)) (coordSiLU k) :=
  dot_rotary_relative_phase (coordSiLU q) (coordSiLU k) queryAngle keyAngle

/-- A finite head sums rotary blocks, each with its own frequency. -/
noncomputable def blockPreSiLUScore {I : Type*} [Fintype I] (frequency : I → ℝ)
    (q k : I → Block) (queryPosition keyPosition : ℝ) : ℝ :=
  ∑ i, preScore coordSiLU coordSiLU (q i) (k i)
    (frequency i * queryPosition) (frequency i * keyPosition)

theorem block_pre_silu_common_shift {I : Type*} [Fintype I] (frequency : I → ℝ)
    (q k : I → Block) (queryPosition keyPosition shift : ℝ) :
    blockPreSiLUScore frequency q k (queryPosition + shift) (keyPosition + shift) =
      blockPreSiLUScore frequency q k queryPosition keyPosition := by
  simp only [blockPreSiLUScore, mul_add, pre_silu_common_shift]

noncomputable def postSiLUScore (q k : Block) (queryAngle keyAngle : ℝ) : ℝ :=
  dot (coordSiLU (rotate queryAngle q)) (coordSiLU (rotate keyAngle k))

private theorem silu_odd_difference (t : ℝ) :
    KAM.SiLUBinding.silu t - KAM.SiLUBinding.silu (-t) = t := by
  have p : 0 < Real.exp t := Real.exp_pos _
  have a : 1 + Real.exp t ≠ 0 := (by positivity : 0 < 1 + Real.exp t).ne'
  have b : 1 + (Real.exp t)⁻¹ ≠ 0 := (by positivity : 0 < 1 + (Real.exp t)⁻¹).ne'
  simp only [KAM.SiLUBinding.silu, neg_neg, Real.exp_neg]
  field_simp [p.ne', a, b]
  ring

private theorem fixture_rotate_pi : rotate Real.pi (1, 1) = (-1, -1) := by
  norm_num [rotate, Real.sin_pi, Real.cos_pi]

private theorem fixture_rotate_zero : rotate 0 (1, 1) = (1, 1) := by
  norm_num [rotate]

/-- The score difference for a fixed pair of nonzero content blocks is exact. -/
theorem post_silu_half_turn_gap :
    postSiLUScore (1, 1) (1, 1) 0 0 -
        postSiLUScore (1, 1) (1, 1) Real.pi Real.pi =
      2 * ((Real.exp 1 - 1) / (Real.exp 1 + 1)) := by
  let f := KAM.SiLUBinding.silu
  calc
    _ = 2 * ((f 1 + f (-1)) * (f 1 - f (-1))) := by
      simp only [postSiLUScore, fixture_rotate_zero, fixture_rotate_pi, coordSiLU, dot, f]
      ring
    _ = _ := by
      change 2 * (KAM.SiLUBinding.interaction 1 * (f 1 - f (-1))) = _
      rw [silu_odd_difference 1, mul_one, KAM.SiLUBinding.interaction_formula 1, one_mul]

/-- Both content blocks stay fixed at (1,1). The common half-turn changes the
strictly positive score even though the relative phase stays zero. -/
theorem post_silu_half_turn_counterexample :
    0 < postSiLUScore (1, 1) (1, 1) Real.pi Real.pi ∧
      postSiLUScore (1, 1) (1, 1) Real.pi Real.pi <
        postSiLUScore (1, 1) (1, 1) 0 0 := by
  have hneg : KAM.SiLUBinding.silu (-1) < 0 := by
    unfold KAM.SiLUBinding.silu
    exact div_neg_of_neg_of_pos (by norm_num) (by positivity)
  constructor
  · simp only [postSiLUScore, fixture_rotate_pi, coordSiLU, dot]
    have h : 0 < KAM.SiLUBinding.silu (-1) * KAM.SiLUBinding.silu (-1) :=
      mul_pos_of_neg_of_neg hneg hneg
    exact add_pos h h
  · apply sub_pos.mp
    rw [post_silu_half_turn_gap]
    have hExp : 1 < Real.exp 1 := Real.one_lt_exp_iff.mpr (by norm_num)
    exact mul_pos (by norm_num) (div_pos (sub_pos.mpr hExp) (by positivity))

noncomputable def scale (factor : ℝ) (x : Block) : Block :=
  (factor * x.1, factor * x.2)

/-- The scalar function can be arbitrary. Its argument is the squared norm. -/
noncomputable def radialGate (g : ℝ → ℝ) (x : Block) : Block :=
  scale (g (dot x x)) x

theorem radial_gate_commutes_with_rotation (g : ℝ → ℝ) (angle : ℝ) (x : Block) :
    radialGate g (rotate angle x) = rotate angle (radialGate g x) := by
  simp only [radialGate, dot_common_rotation]
  apply Prod.ext <;> simp only [scale, rotate] <;> ring

noncomputable def radialPostScore (queryGate keyGate : ℝ → ℝ) (q k : Block)
    (queryAngle keyAngle : ℝ) : ℝ :=
  dot (radialGate queryGate (rotate queryAngle q)) (radialGate keyGate (rotate keyAngle k))

/-- The radial gates rescale the relative-phase score by two content-only factors. -/
theorem post_radial_relative_phase (queryGate keyGate : ℝ → ℝ) (q k : Block)
    (queryAngle keyAngle : ℝ) :
    radialPostScore queryGate keyGate q k queryAngle keyAngle =
      queryGate (dot q q) * keyGate (dot k k) *
        dot (rotate (queryAngle - keyAngle) q) k := by
  simp only [radialPostScore, radial_gate_commutes_with_rotation, dot_rotary_relative_phase]
  simp only [radialGate, scale, rotate, dot]
  ring

theorem post_radial_common_shift (queryGate keyGate : ℝ → ℝ) (q k : Block)
    (queryAngle keyAngle shift : ℝ) :
    radialPostScore queryGate keyGate q k (queryAngle + shift) (keyAngle + shift) =
      radialPostScore queryGate keyGate q k queryAngle keyAngle := by
  simpa only [radialPostScore, radial_gate_commutes_with_rotation, preScore] using
    pre_score_common_shift (radialGate queryGate) (radialGate keyGate) q k queryAngle keyAngle shift

end KAM.RotarySiLUOrder
