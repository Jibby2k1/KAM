import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.LatticeKeyWrite

noncomputable section

variable {I : Type*} [Fintype I]

def polynomialWeight (w : I → ℝ) (k : I → ℕ) (t : ℝ) (i : I) : ℝ :=
  w i * t ^ k i

def polynomialWrite (w : I → ℝ) (k : I → ℕ) (v : I → ℝ) (t : ℝ) : ℝ :=
  (∑ i, polynomialWeight w k t i * v i) / (∑ i, polynomialWeight w k t i)

theorem exp_nat_times_query (n : ℕ) (q : ℝ) :
    Real.exp ((n : ℝ) * q) = Real.exp q ^ n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.cast_succ, add_mul, one_mul, Real.exp_add, ih, pow_succ]

theorem softmax_write_polynomial (w : I → ℝ) (k : I → ℕ) (v : I → ℝ) (q : ℝ) :
    (∑ i, w i * Real.exp ((k i : ℝ) * q) * v i) /
      (∑ i, w i * Real.exp ((k i : ℝ) * q)) =
      polynomialWrite w k v (Real.exp q) := by
  simp only [polynomialWrite, polynomialWeight, exp_nat_times_query]

theorem denominator_pos [Nonempty I] (w : I → ℝ) (k : I → ℕ) (t : ℝ)
    (hw : ∀ i, 0 < w i) (ht : 0 < t) : 0 < ∑ i, polynomialWeight w k t i := by
  classical
  exact Finset.sum_pos (fun i _ => mul_pos (hw i) (pow_pos ht _)) Finset.univ_nonempty

theorem write_threshold_iff [Nonempty I] (w : I → ℝ) (k : I → ℕ) (v : I → ℝ)
    (t y : ℝ) (hw : ∀ i, 0 < w i) (ht : 0 < t) :
    y ≤ polynomialWrite w k v t ↔ 0 ≤ ∑ i, polynomialWeight w k t i * (v i - y) := by
  unfold polynomialWrite
  rw [le_div_iff₀ (denominator_pos w k t hw ht)]
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, sub_nonneg, mul_comm y]

omit [Fintype I] in
theorem pairwise_score_budget_iff (k : I → ℕ) (q R : ℝ) (hR : 0 < R) :
    (∀ i j, (k i : ℝ) * q - (k j : ℝ) * q ≤ Real.log R) ↔
      ∀ i j, Real.exp q ^ k i ≤ R * Real.exp q ^ k j := by
  constructor
  · intro h i j
    have e := Real.exp_le_exp.mpr (h i j)
    rw [Real.exp_sub, Real.exp_log hR, exp_nat_times_query, exp_nat_times_query,
      div_le_iff₀ (pow_pos (Real.exp_pos q) _)] at e
    exact e
  · intro h i j
    apply Real.exp_le_exp.mp
    rw [Real.exp_sub, Real.exp_log hR, exp_nat_times_query, exp_nat_times_query,
      div_le_iff₀ (pow_pos (Real.exp_pos q) _)]
    exact h i j

def interiorValue (t : ℝ) : ℝ := t / (1 + t + 2 * t^2)

theorem interior_denom_pos (t : ℝ) (ht : 0 < t) : 0 < 1 + t + 2 * t^2 := by
  positivity

theorem weighted_three_key_global_bound (t : ℝ) (ht : 0 < t) :
    interiorValue t ≤ 1 / (1 + 2 * Real.sqrt 2) := by
  have hs : (Real.sqrt 2)^2 = 2 := Real.sq_sqrt (by norm_num)
  have pos : 0 < 1 + 2 * Real.sqrt 2 := by positivity
  rw [interiorValue, div_le_div_iff₀ (interior_denom_pos t ht) pos, one_mul]
  have eq : 1 + t + 2*t^2 - t*(1 + 2*Real.sqrt 2) = (Real.sqrt 2*t-1)^2 := by
    nlinarith [congrArg (fun x : ℝ => x*t^2) hs]
  rw [← sub_nonneg, eq]
  positivity

theorem weighted_three_key_global_attained :
    interiorValue (1 / Real.sqrt 2) = 1 / (1 + 2 * Real.sqrt 2) := by
  have hs : (Real.sqrt 2)^2 = 2 := Real.sq_sqrt (by norm_num)
  have h : 0 < Real.sqrt 2 := Real.sqrt_pos.2 (by norm_num)
  have pos : 0 < 1 + 2 * Real.sqrt 2 := by positivity
  rw [interiorValue, div_eq_div_iff (interior_denom_pos _ (by positivity)).ne' pos.ne']
  field_simp
  nlinarith

theorem weighted_three_key_budget_bound (t : ℝ) (ht : (3:ℝ)/4 ≤ t) :
    interiorValue t ≤ (6:ℝ)/23 := by
  have hp : 0 < t := by linarith
  rw [interiorValue, div_le_div_iff₀ (interior_denom_pos t hp) (by norm_num : (0:ℝ) < 23)]
  have fact : 6*(1+t+2*t^2) - 23*t = (4*t-3)*(3*t-2) := by ring
  have left : 0 ≤ 4*t-3 := by linarith
  have right : 0 ≤ 3*t-2 := by linarith
  rw [← sub_nonneg]
  have positive := mul_nonneg left right
  linarith [fact]

theorem bounded_factor_forces_budget_floor (t : ℝ) (ht : 0 < t)
    (h : 1 ≤ (16:ℝ)/9 * t^2) : (3:ℝ)/4 ≤ t := by
  by_contra! small
  have hsmall : t^2 < ((3:ℝ)/4)^2 :=
    (sq_lt_sq₀ ht.le (by norm_num)).2 small
  linarith

theorem weighted_three_key_budget_attained : interiorValue ((3:ℝ)/4) = (6:ℝ)/23 := by
  norm_num [interiorValue]

theorem explicit_target_separation :
    (6:ℝ)/23 < (261:ℝ)/1000 ∧ (261:ℝ)/1000 < 1/(1+2*Real.sqrt 2) := by
  constructor
  · norm_num
  · have hpos : 0 ≤ Real.sqrt 2 := Real.sqrt_nonneg _
    have hs : (Real.sqrt 2)^2 = 2 := Real.sq_sqrt (by norm_num)
    have root_bound : Real.sqrt 2 < (99:ℝ)/70 := by
      by_contra! h
      have hsq := (sq_le_sq₀ (by norm_num : (0:ℝ) ≤ 99/70) hpos).2 h
      linarith
    apply (lt_div_iff₀ (by positivity : 0 < 1+2*Real.sqrt 2)).2
    linarith

theorem explicit_target_reached_without_budget :
    ∃ t : ℝ, 0 < t ∧ interiorValue t = (261:ℝ)/1000 := by
  let t : ℝ := (739 + Real.sqrt 1153) / 1044
  have ht : 0 < t := by unfold t; positivity
  refine ⟨t, ht, ?_⟩
  have hs : (Real.sqrt 1153)^2 = 1153 := Real.sq_sqrt (by norm_num)
  rw [interiorValue, div_eq_iff (interior_denom_pos t ht).ne']
  unfold t
  nlinarith

end

end KAM.LatticeKeyWrite
