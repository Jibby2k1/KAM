import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Exact sufficient conditions for a stationarity certificate under an L2 ridge. -/

namespace KAM.ConvexReadoutCert

open scoped InnerProductSpace BigOperators

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The supported quadratic lower bound at the point being certified. -/
def Supports (f : E → ℝ) (x g : E) (μ : ℝ) : Prop :=
  ∀ y, f x + ⟪g, y - x⟫_ℝ + μ / 2 * ‖y - x‖ ^ 2 ≤ f y

theorem quadratic_completion (μ c d : ℝ) (hμ : 0 < μ) :
    c * d - μ / 2 * d ^ 2 ≤ c ^ 2 / (2 * μ) := by
  apply (le_div_iff₀ (by positivity : 0 < 2 * μ)).2
  nlinarith [sq_nonneg (μ * d - c)]

theorem global_objective_gap {f : E → ℝ} {x g : E} {μ : ℝ}
    (hμ : 0 < μ) (hs : Supports f x g μ) (y : E) :
    f x - f y ≤ ‖g‖ ^ 2 / (2 * μ) := by
  have lower : - (‖g‖ * ‖y - x‖) ≤ ⟪g, y - x⟫_ℝ :=
    (abs_le.mp (abs_real_inner_le_norm g (y - x))).1
  have hy := hs y
  have h := quadratic_completion μ ‖g‖ ‖y - x‖ hμ
  linarith

theorem perturbed_gradient_gap {f : E → ℝ} {x g observed : E} {μ ε : ℝ}
    (hμ : 0 < μ) (hε : 0 ≤ ε) (hs : Supports f x g μ)
    (herr : ‖g - observed‖ ≤ ε) (y : E) :
    f x - f y ≤ (‖observed‖ + ε) ^ 2 / (2 * μ) := by
  have step : ‖g‖ ≤ ‖observed‖ + ε := calc
    ‖g‖ = ‖(g - observed) + observed‖ := by rw [sub_add_cancel]
    _ ≤ ‖g - observed‖ + ‖observed‖ := norm_add_le _ _
    _ ≤ ‖observed‖ + ε := by linarith
  have square : ‖g‖ ^ 2 ≤ (‖observed‖ + ε) ^ 2 := by
    have observedNonneg := add_nonneg (norm_nonneg observed) hε
    exact (sq_le_sq₀ (norm_nonneg g) observedNonneg).2 step
  exact (global_objective_gap hμ hs y).trans
    (div_le_div_of_nonneg_right square (by positivity))

theorem ridge_support {f : E → ℝ} {x h : E} (μ : ℝ)
    (base : Supports f x h 0) :
    Supports (fun z => f z + μ / 2 * ‖z‖ ^ 2) x (h + μ • x) μ := by
  intro y
  have ex : ‖y‖ ^ 2 = ‖x‖ ^ 2 + 2 * ⟪x, y - x⟫_ℝ + ‖y - x‖ ^ 2 := by
    have expansion := norm_add_sq_real x (y - x)
    rw [add_comm x (y - x), sub_add_cancel] at expansion
    exact expansion
  have a := base y
  simp only [zero_div, zero_mul, add_zero] at a
  simp only [inner_add_left, real_inner_smul_left]
  rw [ex]
  linarith

theorem stationary_global_minimum {f : E → ℝ} {x : E} {μ : ℝ}
    (hμ : 0 ≤ μ) (hs : Supports f x 0 μ) (y : E) :
    f x ≤ f y := by
  have h := hs y
  rw [inner_zero_left, add_zero] at h
  linarith [mul_nonneg (div_nonneg hμ (by norm_num : 0 ≤ (2 : ℝ))) (sq_nonneg ‖y - x‖)]

theorem stationary_unique {f : E → ℝ} {x y : E} {μ : ℝ}
    (hμ : 0 < μ) (hs : Supports f x 0 μ) (eq : f y = f x) :
    y = x := by
  have h := hs y
  rw [inner_zero_left, add_zero, eq] at h
  by_contra different
  have hd : 0 < ‖y - x‖ := norm_pos_iff.2 (sub_ne_zero.mpr different)
  have hpos : 0 < μ / 2 * ‖y - x‖ ^ 2 := by positivity
  linarith

theorem parameter_distance {f : E → ℝ} {x g y : E} {μ : ℝ}
    (hμ : 0 < μ) (hx : Supports f x g μ) (hy : Supports f y 0 μ) :
    ‖y - x‖ ≤ ‖g‖ / μ := by
  have yx := hx y
  have xy := hy x
  rw [inner_zero_left, add_zero, norm_sub_rev x y] at xy
  have inner := (abs_le.mp (abs_real_inner_le_norm g (y - x))).1
  have h : μ * ‖y - x‖ ^ 2 ≤ ‖g‖ * ‖y - x‖ := by linarith
  rcases (norm_nonneg (y - x)).eq_or_lt with hz | hp
  · rw [← hz]
    positivity
  · apply (le_div_iff₀ hμ).2
    have k : (‖y - x‖ * μ) * ‖y - x‖ ≤ ‖g‖ * ‖y - x‖ := by
      calc
        _ = μ * ‖y - x‖ ^ 2 := by ring
        _ ≤ _ := h
    exact (mul_le_mul_iff_left₀ hp).1 k

theorem sharp_quadratic_bound (μ x : ℝ) (hμ : 0 < μ) :
    μ / 2 * x ^ 2 = (μ * x) ^ 2 / (2 * μ) := by
  field_simp

theorem weighted_variance_is_square_sum {ι : Type*} [Fintype ι] (p z : ι → ℝ)
    (weights_sum : (∑ i, p i) = 1) :
    (∑ i, p i * (z i - ∑ j, p j * z j) ^ 2) =
      (∑ i, p i * (z i) ^ 2) - (∑ i, p i * z i) ^ 2 := by
  let m := ∑ i, p i * z i
  change (∑ i, p i * (z i - m) ^ 2) = (∑ i, p i * (z i) ^ 2) - m ^ 2
  calc
    _ = ∑ i, (p i * (z i) ^ 2 - (2 * m) * (p i * z i) + m ^ 2 * p i) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = (∑ i, p i * (z i) ^ 2) - m ^ 2 := by
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
        weights_sum]
      change _ - 2 * m * m + m ^ 2 * 1 = _
      ring

theorem simplex_directional_variance_nonnegative {ι : Type*} [Fintype ι] (p z : ι → ℝ)
    (nonnegative : ∀ i, 0 ≤ p i) (normalized : (∑ i, p i) = 1) :
    0 ≤ (∑ i, p i * (z i) ^ 2) - (∑ i, p i * z i) ^ 2 := by
  rw [← weighted_variance_is_square_sum p z normalized]
  exact Finset.sum_nonneg (fun i _ => mul_nonneg (nonnegative i) (sq_nonneg _))

theorem ridge_directional_curvature_lower_bound {ι : Type*} [Fintype ι] (p z : ι → ℝ)
    (nonnegative : ∀ i, 0 ≤ p i) (normalized : (∑ i, p i) = 1) (μ d : ℝ) :
    μ * d ^ 2 ≤ ((∑ i, p i * (z i) ^ 2) - (∑ i, p i * z i) ^ 2) + μ * d ^ 2 := by
  linarith [simplex_directional_variance_nonnegative p z nonnegative normalized]

end KAM.ConvexReadoutCert
