import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Dynamics of a single scalar coefficient realized by two multiplicative factors. -/

open Filter Topology

namespace KAM.FactorProductConvergence

noncomputable def loss (t a b : ℝ) : ℝ := (a * b - t ^ 2) ^ 2 / 2

def update (t η a b : ℝ) : ℝ × ℝ :=
  (a - η * (a * b - t ^ 2) * b, b - η * (a * b - t ^ 2) * a)

def alignedStep (t η z : ℝ) : ℝ := z + η * z * (t ^ 2 - z ^ 2)

def opposedStep (t η z : ℝ) : ℝ := z * (1 - η * (z ^ 2 + t ^ 2))

def alignedPath (t η z : ℝ) : ℕ → ℝ
  | 0 => z
  | n + 1 => alignedStep t η (alignedPath t η z n)

/-- Exact increment identifies the linear first variation of the squared loss. -/
theorem loss_increment_left (t a b h : ℝ) :
    loss t (a + h) b - loss t a b =
      h * (a * b - t ^ 2) * b + (h * b) ^ 2 / 2 := by
  unfold loss
  ring

theorem loss_increment_right (t a b h : ℝ) :
    loss t a (b + h) - loss t a b =
      h * (a * b - t ^ 2) * a + (h * a) ^ 2 / 2 := by
  unfold loss
  ring

theorem zero_is_fixed (t η : ℝ) : update t η 0 0 = (0, 0) := by
  simp [update]

theorem equal_factors_invariant (t η z : ℝ) :
    update t η z z = (alignedStep t η z, alignedStep t η z) := by
  simp only [update, alignedStep, Prod.mk.injEq]
  constructor <;> ring

theorem opposed_factors_invariant (t η z : ℝ) :
    update t η z (-z) = (opposedStep t η z, -opposedStep t η z) := by
  simp only [update, opposedStep, Prod.mk.injEq]
  constructor <;> ring

theorem squared_imbalance_step (t η a b : ℝ) :
    (update t η a b).1 ^ 2 - (update t η a b).2 ^ 2 =
      (a ^ 2 - b ^ 2) * (1 - η ^ 2 * (a * b - t ^ 2) ^ 2) := by
  simp only [update]
  ring

theorem aligned_gap_factorization (t η z : ℝ) :
    t - alignedStep t η z = (t - z) * (1 - η * z * (t + z)) := by
  unfold alignedStep
  ring

private theorem aligned_factor_nonnegative {t η z : ℝ} (η₀ : 0 ≤ η)
    (z₀ : 0 ≤ z) (zt : z ≤ t) (small : η * (2 * t ^ 2) ≤ 1) :
    0 ≤ 1 - η * z * (t + z) := by
  have t₀ : 0 ≤ t := z₀.trans zt
  have stages : z * (t + z) ≤ t * (2 * t) :=
    mul_le_mul zt (by linarith) (by positivity) t₀
  have pol := mul_le_mul_of_nonneg_left stages η₀
  have algebra : η * z * (t + z) ≤ η * (2 * t ^ 2) := by
    calc
      η * z * (t + z) = η * (z * (t + z)) := mul_assoc _ _ _
      _ ≤ η * (t * (2 * t)) := pol
      _ = η * (2 * t ^ 2) := by ring
  linarith [algebra.trans small]

theorem aligned_step_within_interval {t η z : ℝ} (η₀ : 0 ≤ η)
    (z₀ : 0 ≤ z) (zt : z ≤ t) (small : η * (2 * t ^ 2) ≤ 1) :
    z ≤ alignedStep t η z ∧ alignedStep t η z ≤ t := by
  have t₀ : 0 ≤ t := z₀.trans zt
  have diff : 0 ≤ t ^ 2 - z ^ 2 := by nlinarith [mul_nonneg (sub_nonneg.mpr zt) (add_nonneg t₀ z₀)]
  constructor
  · unfold alignedStep
    exact le_add_of_nonneg_right (mul_nonneg (mul_nonneg η₀ z₀) diff)
  · have gap := mul_nonneg (sub_nonneg.mpr zt) (aligned_factor_nonnegative η₀ z₀ zt small)
    rw [← aligned_gap_factorization] at gap
    exact sub_nonneg.mp gap

theorem aligned_step_strict {t η z : ℝ} (η₀ : 0 < η)
    (z₀ : 0 < z) (zt : z < t) : z < alignedStep t η z := by
  have diff : 0 < t ^ 2 - z ^ 2 := by
    nlinarith [mul_pos (sub_pos.mpr zt) (show 0 < t + z by linarith)]
  unfold alignedStep
  exact lt_add_of_pos_right z (mul_pos (mul_pos η₀ z₀) diff)

theorem aligned_path_within_interval {t η z : ℝ} (η₀ : 0 ≤ η)
    (z₀ : 0 ≤ z) (zt : z ≤ t) (small : η * (2 * t ^ 2) ≤ 1) (n : ℕ) :
    z ≤ alignedPath t η z n ∧ alignedPath t η z n ≤ t := by
  induction n with
  | zero =>
      exact ⟨le_rfl, zt⟩
  | succ n ih =>
      have step := aligned_step_within_interval η₀ (z₀.trans ih.1) ih.2 small
      exact ⟨ih.1.trans step.1, step.2⟩

theorem aligned_path_early_growth {t η z : ℝ} (η₀ : 0 ≤ η)
    (z₀ : 0 ≤ z) (zt : z ≤ t) (small : η * (2 * t ^ 2) ≤ 1) (n : ℕ) :
    alignedPath t η z n ≤ (1 + η * t ^ 2) ^ n * z := by
  induction n with
  | zero => simp [alignedPath]
  | succ n ih =>
      have v₀ := z₀.trans (aligned_path_within_interval η₀ z₀ zt small n).1
      have discarded := mul_nonneg (mul_nonneg η₀ v₀) (sq_nonneg (alignedPath t η z n))
      have coeff : 0 ≤ 1 + η * t ^ 2 := by positivity
      calc
        alignedPath t η z (n + 1) ≤ (1 + η * t ^ 2) * alignedPath t η z n := by
          change alignedStep t η (alignedPath t η z n) ≤ _
          unfold alignedStep
          nlinarith only [discarded]
        _ ≤ (1 + η * t ^ 2) * ((1 + η * t ^ 2) ^ n * z) :=
          mul_le_mul_of_nonneg_left ih coeff
        _ = (1 + η * t ^ 2) ^ (n + 1) * z := by rw [pow_succ]; ring

private theorem aligned_rate {t η z : ℝ} (η₀ : 0 ≤ η)
    (z₀ : 0 ≤ z) (zt : z ≤ t) (small : η * (2 * t ^ 2) ≤ 1) :
    0 ≤ 1 - η * z * t := by
  have l : η * z * t ≤ η * z * (t + z) :=
    mul_le_mul_of_nonneg_left (by linarith) (mul_nonneg η₀ z₀)
  linarith [aligned_factor_nonnegative η₀ z₀ zt small]

theorem aligned_path_geometric_gap {t η z : ℝ} (η₀ : 0 ≤ η)
    (z₀ : 0 ≤ z) (zt : z ≤ t) (small : η * (2 * t ^ 2) ≤ 1) (n : ℕ) :
    0 ≤ t - alignedPath t η z n ∧
      t - alignedPath t η z n ≤ (1 - η * z * t) ^ n * (t - z) := by
  have rate₀ := aligned_rate η₀ z₀ zt small
  have t₀ : 0 ≤ t := z₀.trans zt
  induction n with
  | zero => simp [alignedPath, sub_nonneg.mpr zt]
  | succ n ih =>
      let u := alignedPath t η z n
      have hull := aligned_path_within_interval η₀ z₀ zt small n
      have u₀ : 0 ≤ u := z₀.trans hull.1
      have lower : η * z * t ≤ η * u * (t + u) := by
        have lim : z * t ≤ u * (t + u) := mul_le_mul hull.1 (by linarith) t₀ u₀
        simpa only [mul_assoc] using mul_le_mul_of_nonneg_left lim η₀
      have upper : 1 - η * u * (t + u) ≤ 1 - η * z * t := by linarith
      constructor
      · change 0 ≤ t - alignedStep t η u
        rw [aligned_gap_factorization]
        exact mul_nonneg ih.1 (aligned_factor_nonnegative η₀ u₀ hull.2 small)
      · calc
          t - alignedPath t η z (n + 1) =
              (t - u) * (1 - η * u * (t + u)) := aligned_gap_factorization t η u
          _ ≤ (t - u) * (1 - η * z * t) := mul_le_mul_of_nonneg_left upper ih.1
          _ ≤ ((1 - η * z * t) ^ n * (t - z)) * (1 - η * z * t) :=
            mul_le_mul_of_nonneg_right ih.2 rate₀
          _ = (1 - η * z * t) ^ (n + 1) * (t - z) := by rw [pow_succ]; ring

/-- A strictly positive aligned initialization reaches the prescribed magnitude. -/
theorem aligned_path_converges {t η z : ℝ} (η₀ : 0 < η)
    (z₀ : 0 < z) (zt : z ≤ t) (small : η * (2 * t ^ 2) ≤ 1) :
    Tendsto (alignedPath t η z) atTop (𝓝 t) := by
  have r₀ := aligned_rate η₀.le z₀.le zt small
  have r₁ : 1 - η * z * t < 1 := by
    linarith [mul_pos (mul_pos η₀ z₀) (z₀.trans_le zt)]
  have power : Tendsto (fun n : ℕ => (1 - η * z * t) ^ n * (t - z)) atTop (𝓝 0) := by
    simpa only [zero_mul] using (tendsto_pow_atTop_nhds_zero_of_lt_one r₀ r₁).mul_const (t - z)
  have gap : Tendsto (fun n => t - alignedPath t η z n) atTop (𝓝 0) :=
    tendsto_const_nhds.squeeze power
      (fun n => (aligned_path_geometric_gap η₀.le z₀.le zt small n).1)
      (fun n => (aligned_path_geometric_gap η₀.le z₀.le zt small n).2)
  have result := tendsto_const_nhds (x := t) |>.sub gap
  simpa only [sub_sub_cancel, sub_zero] using result

theorem opposed_step_stays_nonpositive_product {t η z : ℝ} (t₀ : 0 ≤ t) (η₀ : 0 ≤ η)
    (z₀ : 0 ≤ z) (zt : z ≤ t) (small : η * (2 * t ^ 2) ≤ 1) :
    0 ≤ opposedStep t η z ∧ opposedStep t η z ≤ z ∧
      -(opposedStep t η z) ^ 2 ≤ 0 := by
  have zz : z ^ 2 ≤ t ^ 2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr zt) (add_nonneg t₀ z₀)]
  have prod_le := mul_le_mul_of_nonneg_left (show z ^ 2 + t ^ 2 ≤ 2 * t ^ 2 by linarith) η₀
  have factor₀ : 0 ≤ 1 - η * (z ^ 2 + t ^ 2) := by linarith
  have factor₁ : 1 - η * (z ^ 2 + t ^ 2) ≤ 1 := by
    have p : 0 ≤ η * (z ^ 2 + t ^ 2) := by positivity
    linarith
  refine ⟨mul_nonneg z₀ factor₀, ?_, neg_nonpos.mpr (sq_nonneg _)⟩
  simpa only [opposedStep, mul_one] using mul_le_mul_of_nonneg_left factor₁ z₀

def opposedPath (t η z : ℝ) : ℕ → ℝ
  | 0 => z
  | n + 1 => opposedStep t η (opposedPath t η z n)

theorem opposed_step_upper {t η z : ℝ} (η₀ : 0 ≤ η) (z₀ : 0 ≤ z) :
    opposedStep t η z ≤ (1 - η * t ^ 2) * z := by
  have dropped := mul_nonneg (mul_nonneg η₀ z₀) (sq_nonneg z)
  unfold opposedStep
  nlinarith only [dropped]

theorem opposed_path_geometric {t η z : ℝ} (η₀ : 0 ≤ η)
    (z₀ : 0 ≤ z) (zt : z ≤ t) (small : η * (2 * t ^ 2) ≤ 1) (n : ℕ) :
    0 ≤ opposedPath t η z n ∧ opposedPath t η z n ≤ z ∧
      opposedPath t η z n ≤ (1 - η * t ^ 2) ^ n * z := by
  have t₀ := z₀.trans zt
  have scale₀ : 0 ≤ 1 - η * t ^ 2 := by
    nlinarith only [small, mul_nonneg η₀ (sq_nonneg t)]
  induction n with
  | zero => simp [opposedPath, z₀]
  | succ n ih =>
      let u := opposedPath t η z n
      have step := opposed_step_stays_nonpositive_product t₀ η₀ ih.1 (ih.2.1.trans zt) small
      refine ⟨step.1, step.2.1.trans ih.2.1, ?_⟩
      calc
        opposedPath t η z (n+1) ≤ (1 - η * t ^ 2) * u := opposed_step_upper η₀ ih.1
        _ ≤ (1 - η * t ^ 2) * ((1 - η * t ^ 2) ^ n * z) :=
          mul_le_mul_of_nonneg_left ih.2.2 scale₀
        _ = (1 - η * t ^ 2) ^ (n+1) * z := by rw [pow_succ]; ring

theorem opposed_path_converges_to_zero {t η z : ℝ} (t₀ : 0 < t) (η₀ : 0 < η)
    (z₀ : 0 ≤ z) (zt : z ≤ t) (small : η * (2 * t ^ 2) ≤ 1) :
    Tendsto (opposedPath t η z) atTop (𝓝 0) := by
  have scale₀ : 0 ≤ 1 - η * t ^ 2 := by
    nlinarith only [small, mul_nonneg η₀.le (sq_nonneg t)]
  have scale₁ : 1 - η * t ^ 2 < 1 := by
    linarith [mul_pos η₀ (pow_pos t₀ 2)]
  have upper : Tendsto (fun n : ℕ => (1 - η * t ^ 2) ^ n * z) atTop (𝓝 0) := by
    simpa only [zero_mul] using (tendsto_pow_atTop_nhds_zero_of_lt_one scale₀ scale₁).mul_const z
  exact tendsto_const_nhds.squeeze upper
    (fun n => (opposed_path_geometric η₀.le z₀ zt small n).1)
    (fun n => (opposed_path_geometric η₀.le z₀ zt small n).2.2)

end KAM.FactorProductConvergence
