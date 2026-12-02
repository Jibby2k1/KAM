import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp

/-! Assignment arithmetic for fixed potential outcomes of mirrored scoring. -/

namespace KAM.FiniteAnswerOrientation

open scoped BigOperators

/-- A zero margin is an incorrect tied decision. -/
noncomputable def hit (margin : ℝ) : ℝ := if 0 < margin then 1 else 0

noncomputable def pooled (forward mirror : ℝ) : ℝ := (forward + mirror) / 2

noncomputable def different (forward mirror : ℝ) : ℝ :=
  if hit forward = hit mirror then 0 else 1

noncomputable def response (forward mirror : ℝ) : ℝ := hit mirror - hit forward

noncomputable def viewMean (p forward mirror : ℝ) : ℝ :=
  (1 - p) * hit forward + p * hit mirror

noncomputable def mean {ι : Type*} [Fintype ι] (f : ι → ℝ) : ℝ :=
  (∑ i, f i) / Fintype.card ι

noncomputable def expectation {α : Type*} [Fintype α] (w f : α → ℝ) : ℝ :=
  ∑ a, w a * f a

/-- B-minus-A scores with gold in A then B become gold-minus-other
    after reversing the first corrected score. -/
theorem corrected_canonical_mean_is_pool (a b offset : ℝ) :
    pooled (offset - a) (b - offset) = (b - a) / 2 := by
  unfold pooled
  ring

/-- Only discordant strict decisions can differ from the fair one-view mean.
    A tied member is a failure and participates in the same identity. -/
theorem strict_gap_exactly_half_on_disagreement (a b : ℝ) :
    |hit (pooled a b) - viewMean (1 / 2) a b| = different a b / 2 := by
  by_cases ha : 0 < a <;> by_cases hb : 0 < b
  · have hp : 0 < pooled a b := by unfold pooled; linarith
    norm_num [hit, viewMean, different, ha, hb, hp]
  · by_cases hp : 0 < pooled a b <;> norm_num [hit, viewMean, different, ha, hb, hp]
  · by_cases hp : 0 < pooled a b <;> norm_num [hit, viewMean, different, ha, hb, hp]
  · have hp : ¬ 0 < pooled a b := by unfold pooled; linarith
    norm_num [hit, viewMean, different, ha, hb, hp]

/-- Averaging the signed gap cannot exceed half the discordance fraction. -/
theorem fair_gap_bounded_by_discordant_fraction {ι : Type*} [Fintype ι]
    (a b : ι → ℝ) :
    |mean (fun i => hit (pooled (a i) (b i)) - viewMean (1 / 2) (a i) (b i))| ≤
      mean (fun i => different (a i) (b i)) / 2 := by
  classical
  have cap := Finset.abs_sum_le_sum_abs (s := (Finset.univ : Finset ι))
    (fun i => hit (pooled (a i) (b i)) - viewMean (1 / 2) (a i) (b i))
  simp_rw [strict_gap_exactly_half_on_disagreement] at cap
  simp only [div_eq_mul_inv, ← Finset.sum_mul] at cap
  have hc : 0 ≤ (Fintype.card ι : ℝ) := Nat.cast_nonneg _
  simp only [mean, abs_div, abs_of_nonneg hc]
  rw [div_right_comm _ (Fintype.card ι : ℝ) 2]
  exact div_le_div_of_nonneg_right (by simpa only [div_eq_mul_inv] using cap) hc

/-- A normalized finite distribution with a fixed quota and equal inclusion
    marginals has common inclusion probability quota divided by panel size.
    Uniform assignment within a quota is one symmetrically distributed case. -/
theorem exchangeable_quota_marginal {α ι : Type*} [Fintype α] [Fintype ι] [Nonempty ι]
    (w : α → ℝ) (x : α → ι → ℝ) (quota p : ℝ)
    (normalized : ∑ s, w s = 1) (exact_quota : ∀ s, ∑ i, x s i = quota)
    (marginal : ∀ i, expectation w (fun s => x s i) = p) :
    p = quota / (Fintype.card ι : ℝ) := by
  classical
  have hc : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  apply (eq_div_iff hc).2
  calc
    p * Fintype.card ι = ∑ _ : ι, p := by simp [nsmul_eq_mul, mul_comm]
    _ = ∑ i, ∑ s, w s * x s i := by simp [expectation] at marginal; simp_rw [marginal]
    _ = ∑ s, ∑ i, w s * x s i := Finset.sum_comm
    _ = quota := by simp_rw [← Finset.mul_sum, exact_quota, ← Finset.sum_mul, normalized, one_mul]

/-- The mean correction from fair assignment factors into the common mirror
    marginal imbalance and the panel's signed orientation response. -/
theorem quota_correction_factors {ι : Type*} [Fintype ι] (a b : ι → ℝ) (p : ℝ) :
    mean (fun i => viewMean p (a i) (b i) - viewMean (1 / 2) (a i) (b i)) =
      (p - 1 / 2) * mean (fun i => response (a i) (b i)) := by
  classical
  have point (i : ι) : viewMean p (a i) (b i) - viewMean (1 / 2) (a i) (b i) =
      (p - 1 / 2) * response (a i) (b i) := by unfold viewMean response; ring
  simp_rw [mean, point, ← Finset.mul_sum, mul_div_assoc]

private theorem abs_response (a b : ℝ) : |response a b| = different a b := by
  by_cases ha : 0 < a <;> by_cases hb : 0 < b <;>
    norm_num [hit, response, different, ha, hb]

/-- The quota correction is bounded by the discordance fraction times the
    absolute global imbalance from one half. -/
theorem quota_correction_bound {ι : Type*} [Fintype ι] (a b : ι → ℝ) (p : ℝ) :
    |mean (fun i => viewMean p (a i) (b i) - viewMean (1 / 2) (a i) (b i))| ≤
      |p - 1 / 2| * mean (fun i => different (a i) (b i)) := by
  classical
  rw [quota_correction_factors, abs_mul]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  have cap := Finset.abs_sum_le_sum_abs (s := (Finset.univ : Finset ι)) (fun i => response (a i) (b i))
  simp_rw [abs_response] at cap
  have hc : 0 ≤ (Fintype.card ι : ℝ) := Nat.cast_nonneg _
  simp only [mean, abs_div, abs_of_nonneg hc]
  exact div_le_div_of_nonneg_right cap hc

/-- Across two readers using the same orientation at one case, the covariance
    is Bernoulli variance times their signed response product. -/
theorem shared_one_case_covariance (a b a' b' p : ℝ) :
    (1 - p) * (hit a - viewMean p a b) * (hit a' - viewMean p a' b') +
      p * (hit b - viewMean p a b) * (hit b' - viewMean p a' b') =
        p * (1 - p) * response a b * response a' b' := by
  unfold viewMean response
  ring

private theorem diagonal_off_contraction {ι : Type*} [Fintype ι] [DecidableEq ι]
    (d e : ι → ℝ) (diagonal off : ℝ) :
    (∑ i, ∑ j, d i * e j * (if i = j then diagonal else off)) / (Fintype.card ι : ℝ)^2 =
      ((diagonal - off) * (∑ i, d i * e i) + off * (∑ i, d i) * (∑ i, e i)) /
        (Fintype.card ι : ℝ)^2 := by
  congr 1
  have point (i j : ι) : d i * e j * (if i = j then diagonal else off) =
      (if i = j then (diagonal - off) * (d i * e i) else 0) + off * d i * e j := by
    split_ifs with h <;> simp_all <;> ring
  simp_rw [point, Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, if_true,
    ← Finset.mul_sum, ← Finset.sum_mul]
  rw [← Finset.mul_sum]

/-- Whole-panel covariance of two fixed response profiles under a shared
    assignment. The same contraction covers independent bits with zero off
    diagonal and the negative off diagonal under a fixed quota. `z` is the
    centered assignment bit, so its weighted means are zero in applications. -/
theorem shared_panel_covariance_contraction {α ι : Type*} [Fintype α] [Fintype ι]
    [DecidableEq ι] (w : α → ℝ) (z : α → ι → ℝ) (d e : ι → ℝ)
    (diagonal off : ℝ)
    (pair : ∀ i j, expectation w (fun a => z a i * z a j) =
      (if i = j then diagonal else off)) :
    expectation w (fun a => mean (fun i => d i * z a i) * mean (fun j => e j * z a j)) =
      ((diagonal - off) * (∑ i, d i * e i) + off * (∑ i, d i) * (∑ i, e i)) /
        (Fintype.card ι : ℝ)^2 := by
  classical
  let entry (a : α) (i j : ι) := d i * e j * (z a i * z a j)
  let n := (Fintype.card ι : ℝ)
  have obs (a : α) : mean (fun i => d i * z a i) * mean (fun j => e j * z a j) =
      (∑ i, ∑ j, entry a i j) / n^2 := by
    unfold mean
    rw [div_mul_div_comm, Finset.sum_mul_sum]
    congr 1
    · apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      dsimp [entry]
      ring
    · simp [n, pow_two]
  have weights (i j : ι) : (∑ a, w a * entry a i j) =
      d i * e j * (if i = j then diagonal else off) := by
    rw [← pair]
    unfold expectation
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro a _
    dsimp [entry]
    ring
  have swap (i : ι) : (∑ a, ∑ j, w a * entry a i j) = ∑ j, ∑ a, w a * entry a i j :=
    Finset.sum_comm
  calc
    _ = (∑ a, w a * ∑ i, ∑ j, entry a i j) / n^2 := by
      simp_rw [expectation, obs, div_eq_mul_inv, ← mul_assoc, Finset.sum_mul]
    _ = (∑ i, ∑ j, ∑ a, w a * entry a i j) / n^2 := by
      congr 1
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      simp_rw [swap]
    _ = _ := by
      simp_rw [weights]
      exact diagonal_off_contraction d e diagonal off

/-- When bits are independent across cases, two readers can covary only where
    both have discordant strict outcomes. The bound is sharp for aligned signs. -/
theorem independent_shared_covariance_bound {ι : Type*} [Fintype ι]
    (a b u v : ι → ℝ) (q : ℝ) (nonneg : 0 ≤ q) (at_most_one : q ≤ 1) :
    |q * (1 - q) * (∑ i, response (a i) (b i) * response (u i) (v i)) /
      (Fintype.card ι : ℝ)^2| ≤
      q * (1 - q) * (∑ i, different (a i) (b i) * different (u i) (v i)) /
        (Fintype.card ι : ℝ)^2 := by
  classical
  have hσ : 0 ≤ q * (1 - q) := mul_nonneg nonneg (by linarith)
  have hc : 0 ≤ (Fintype.card ι : ℝ)^2 := sq_nonneg _
  rw [abs_div, abs_mul, abs_of_nonneg hσ, abs_of_nonneg hc]
  apply div_le_div_of_nonneg_right _ hc
  apply mul_le_mul_of_nonneg_left _ hσ
  have cap := Finset.abs_sum_le_sum_abs (s := (Finset.univ : Finset ι))
    (fun i => response (a i) (b i) * response (u i) (v i))
  simpa only [abs_mul, abs_response] using cap

/-- If assignment counts are fixed, centered bits sum to zero. Exchangeable
    off-diagonal moments must offset the diagonal variance. -/
theorem fixed_quota_off_diagonal_covariance {α ι : Type*} [Fintype α] [Fintype ι] [DecidableEq ι]
    (w : α → ℝ) (z : α → ι → ℝ) (i : ι) (diagonal off : ℝ)
    (nondegenerate : 1 < Fintype.card ι)
    (centered_quota : ∀ s, ∑ j, z s j = 0)
    (same : expectation w (fun s => z s i * z s i) = diagonal)
    (others : ∀ j, i ≠ j → expectation w (fun s => z s i * z s j) = off) :
    off = -diagonal / ((Fintype.card ι : ℝ) - 1) := by
  classical
  have row : ∑ j, expectation w (fun s => z s i * z s j) = 0 := by
    unfold expectation
    rw [Finset.sum_comm]
    simp_rw [← mul_assoc, ← Finset.mul_sum, centered_quota, mul_zero, Finset.sum_const_zero]
  have point (j : ι) : expectation w (fun s => z s i * z s j) =
      (if i = j then diagonal - off else 0) + off := by
    by_cases h : i = j
    · subst j; rw [if_pos rfl, same]; ring
    · rw [if_neg h, others j h, zero_add]
  simp_rw [point, Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, if_true] at row
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at row
  have hn : (1 : ℝ) < Fintype.card ι := by exact_mod_cast nondegenerate
  apply (eq_div_iff (ne_of_gt (sub_pos.mpr hn))).2
  nlinarith

end KAM.FiniteAnswerOrientation
