import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
Exact output-preserving changes of coordinates for dot retrieval and a
normalized vector bank. The value theorems are stated for one output
coordinate. Curvature is illustrated in a scalar bilinear score.
-/

namespace KAM.LearnedBankGauges

open scoped BigOperators

noncomputable def dot {I : Type*} [Fintype I] (q k : I → ℝ) : ℝ := ∑ i, q i * k i

/-- Translating every bank key adds a common query-dependent score. -/
theorem translated_key_score {I : Type*} [Fintype I] (q k shift : I → ℝ) :
    dot q (fun i => k i + shift i) = dot q k + dot q shift := by
  simp only [dot, mul_add, Finset.sum_add_distrib]

/-- The shift preserves pairwise strict rank comparisons. -/
theorem translated_keys_preserve_rank {I : Type*} [Fintype I] (q a b shift : I → ℝ) :
    dot q (fun i => a i + shift i) < dot q (fun i => b i + shift i) ↔ dot q a < dot q b := by
  simp only [translated_key_score, add_lt_add_iff_right]

/-- Reciprocal query and key scaling preserves their dot score. -/
theorem reciprocal_query_key_scale {I : Type*} [Fintype I] (q k : I → ℝ) (scale : ℝ)
    (nonzero : scale ≠ 0) :
    dot (fun i => scale * q i) (fun i => k i / scale) = dot q k := by
  unfold dot
  apply Finset.sum_congr rfl
  intro i _
  field_simp

/-- A common value translation cancels an opposite translation of the global term. -/
theorem value_shift_cancels_global_offset {I : Type*} (support : Finset I)
    (weights values : I → ℝ) (global shift : ℝ)
    (normalized : ∑ i ∈ support, weights i = 1) :
    ((∑ i ∈ support, weights i * (values i + shift)) + (global - shift)) =
      (∑ i ∈ support, weights i * values i) + global := by
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, normalized, one_mul]
  ring

/-- Inverse gate scaling cancels common scaling of the values and global term. -/
theorem scaled_gate_values_residual {I : Type*} (support : Finset I)
    (weights values : I → ℝ) (gate global scale : ℝ) (nonzero : scale ≠ 0) :
    (gate / scale) * ((∑ i ∈ support, weights i * (scale * values i)) + scale * global) =
      gate * ((∑ i ∈ support, weights i * values i) + global) := by
  have summed : (∑ i ∈ support, weights i * (scale * values i)) =
      scale * (∑ i ∈ support, weights i * values i) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [summed, ← mul_add]
  field_simp

noncomputable def scalarLoss (q k y : ℝ) : ℝ := (q * k - y)^2 / 2

theorem bilinear_squared_loss_query_second_derivative (q k y : ℝ) :
    deriv (fun x => deriv (fun v => scalarLoss v k y) x) q = k^2 := by
  have affine (x : ℝ) : HasDerivAt (fun v : ℝ => v * k - y) k x := by
    have linear : HasDerivAt (fun v : ℝ => v * k) k x := by
      simpa only [id_eq, one_mul] using (hasDerivAt_id x).mul_const k
    simpa only [sub_zero] using HasDerivAt.fun_sub linear (hasDerivAt_const x y)
  have first (x : ℝ) : deriv (fun v => scalarLoss v k y) x = (x * k - y) * k := by
    have h := (((affine x).pow 2).div_const 2).deriv
    change deriv (fun v => scalarLoss v k y) x = _ at h
    rw [h]
    ring
  simp_rw [first]
  rw [((affine q).mul_const k).deriv]
  ring

/-- An equal-score rescaling changes this coordinate curvature by an inverse square. -/
theorem same_score_inverse_square_query_curvature (q k y scale : ℝ) (nonzero : scale ≠ 0) :
    (scale * q) * (k / scale) = q * k ∧
    deriv (fun x => deriv (fun v => scalarLoss v (k / scale) y) x) (scale * q) =
      deriv (fun x => deriv (fun v => scalarLoss v k y) x) q / scale^2 := by
  constructor
  · field_simp
  · rw [bilinear_squared_loss_query_second_derivative, bilinear_squared_loss_query_second_derivative]
    ring

end KAM.LearnedBankGauges
