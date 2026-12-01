import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.AdaptiveForecastMixture

/-!
Positive realized likelihoods for two experts on a finite path. The prior
gives each expert mass one half. The updates below only multiply expert
likelihoods. A positive fixed-share hazard requires a different argument.
-/

noncomputable def posteriorB (a b : ℝ) : ℝ := b / (a + b)

noncomputable def mixtureMass (a b : ℝ) : ℝ := (a + b) / 2

noncomputable def forecast (a b p q : ℝ) : ℝ := (a*p + b*q) / (a + b)

noncomputable def realizedLoss (p : ℝ) : ℝ := -Real.log p

def PositivePath (xs : List (ℝ × ℝ)) : Prop :=
  ∀ x ∈ xs, 0 < x.1 ∧ 0 < x.2

noncomputable def expertA (xs : List (ℝ × ℝ)) : ℝ := (xs.map Prod.fst).prod

noncomputable def expertB (xs : List (ℝ × ℝ)) : ℝ := (xs.map Prod.snd).prod

noncomputable def forecastProduct : ℝ → ℝ → List (ℝ × ℝ) → ℝ
  | _, _, [] => 1
  | a, b, (p,q) :: xs => forecast a b p q * forecastProduct (a*p) (b*q) xs

noncomputable def cumulativeLoss : ℝ → ℝ → List (ℝ × ℝ) → ℝ
  | _, _, [] => 0
  | a, b, (p,q) :: xs => realizedLoss (forecast a b p q) + cumulativeLoss (a*p) (b*q) xs

theorem posterior_weight_bounds {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    0 < posteriorB a b ∧ posteriorB a b < 1 := by
  have hsum : 0 < a + b := add_pos ha hb
  unfold posteriorB
  exact ⟨div_pos hb hsum, (div_lt_one hsum).mpr (by linarith)⟩

theorem forecast_is_posterior_average {a b : ℝ} (p q : ℝ)
    (ha : 0 < a) (hb : 0 < b) :
    forecast a b p q = (1 - posteriorB a b)*p + posteriorB a b*q := by
  unfold forecast posteriorB
  field_simp [ne_of_gt (add_pos ha hb)]
  ring

theorem posterior_update {a b p q : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hp : 0 < p) (hq : 0 < q) :
    posteriorB (a*p) (b*q) = posteriorB a b * q / forecast a b p q := by
  unfold posteriorB forecast
  field_simp [ne_of_gt (add_pos ha hb), ne_of_gt (add_pos (mul_pos ha hp) (mul_pos hb hq))]

theorem forecast_is_likelihood_ratio (a b p q : ℝ) :
    forecast a b p q = mixtureMass (a*p) (b*q) / mixtureMass a b := by
  unfold forecast mixtureMass
  rw [div_div_div_cancel_right₀ (by norm_num : (2 : ℝ) ≠ 0)]

private theorem mass_pos {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    0 < mixtureMass a b := by
  unfold mixtureMass
  positivity

theorem one_step_loss_telescopes {a b p q : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hp : 0 < p) (hq : 0 < q) :
    realizedLoss (forecast a b p q) =
      realizedLoss (mixtureMass (a*p) (b*q)) - realizedLoss (mixtureMass a b) := by
  rw [forecast_is_likelihood_ratio]
  unfold realizedLoss
  rw [Real.log_div (ne_of_gt (mass_pos (mul_pos ha hp) (mul_pos hb hq))) (ne_of_gt (mass_pos ha hb))]
  ring

private theorem tail_positive {x : ℝ × ℝ} {xs : List (ℝ × ℝ)} (h : PositivePath (x :: xs)) :
    PositivePath xs :=
  fun y hm => h y (List.mem_cons_of_mem x hm)

theorem finite_forecast_product {a b : ℝ} (xs : List (ℝ × ℝ))
    (hx : PositivePath xs) (ha : 0 < a) (hb : 0 < b) :
    forecastProduct a b xs = mixtureMass (a * expertA xs) (b * expertB xs) / mixtureMass a b := by
  induction xs generalizing a b with
  | nil =>
    simp [forecastProduct, expertA, expertB, ne_of_gt (mass_pos ha hb)]
  | cons top xs ih =>
    rcases top with ⟨p,q⟩
    have h := hx (p,q) List.mem_cons_self
    rw [forecastProduct, ih (tail_positive hx) (mul_pos ha h.1) (mul_pos hb h.2),
      forecast_is_likelihood_ratio]
    simp only [expertA, expertB, List.map_cons, List.prod_cons]
    rw [← mul_assoc, ← mul_assoc]
    field_simp [ne_of_gt (mass_pos ha hb), ne_of_gt (mass_pos (mul_pos ha h.1) (mul_pos hb h.2))]

theorem equal_prior_forecast_product (xs : List (ℝ × ℝ)) (hx : PositivePath xs) :
    forecastProduct 1 1 xs = mixtureMass (expertA xs) (expertB xs) := by
  rw [finite_forecast_product xs hx (by norm_num) (by norm_num)]
  simp only [one_mul]
  have h : mixtureMass 1 1 = 1 := by norm_num [mixtureMass]
  simp [h]

theorem cumulative_loss_telescopes {a b : ℝ} (xs : List (ℝ × ℝ))
    (hx : PositivePath xs) (ha : 0 < a) (hb : 0 < b) :
    cumulativeLoss a b xs =
      realizedLoss (mixtureMass (a * expertA xs) (b * expertB xs)) - realizedLoss (mixtureMass a b) := by
  induction xs generalizing a b with
  | nil =>
    simp [cumulativeLoss, expertA, expertB]
  | cons top xs ih =>
    rcases top with ⟨p,q⟩
    have h := hx (p,q) List.mem_cons_self
    rw [cumulativeLoss, one_step_loss_telescopes ha hb h.1 h.2,
      ih (tail_positive hx) (mul_pos ha h.1) (mul_pos hb h.2)]
    simp only [expertA, expertB, List.map_cons, List.prod_cons]
    rw [← mul_assoc, ← mul_assoc]
    ring

theorem equal_prior_cumulative_loss (xs : List (ℝ × ℝ)) (hx : PositivePath xs) :
    cumulativeLoss 1 1 xs = realizedLoss (mixtureMass (expertA xs) (expertB xs)) := by
  rw [cumulative_loss_telescopes xs hx (by norm_num) (by norm_num)]
  simp only [one_mul]
  have h : mixtureMass 1 1 = 1 := by norm_num [mixtureMass]
  simp [h, realizedLoss]

private theorem list_prod_pos {xs : List ℝ} (hx : ∀ x ∈ xs, 0 < x) : 0 < xs.prod := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.prod_cons]
    exact mul_pos (hx x List.mem_cons_self) (ih (fun y hy => hx y (List.mem_cons_of_mem x hy)))

private theorem positive_fst {xs : List (ℝ × ℝ)} (h : PositivePath xs) :
    ∀ x ∈ xs.map Prod.fst, 0 < x := by
  intro x hm
  obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hm
  exact (h y hy).1

private theorem positive_snd {xs : List (ℝ × ℝ)} (h : PositivePath xs) :
    ∀ x ∈ xs.map Prod.snd, 0 < x := by
  intro x hm
  obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hm
  exact (h y hy).2

theorem sum_realized_loss_is_product_loss (xs : List ℝ) (hx : ∀ x ∈ xs, 0 < x) :
    (xs.map realizedLoss).sum = realizedLoss xs.prod := by
  induction xs with
  | nil => simp [realizedLoss]
  | cons x xs ih =>
    have hp : ∀ y ∈ xs, 0 < y := fun y hy => hx y (List.mem_cons_of_mem x hy)
    simp only [List.map_cons, List.sum_cons, List.prod_cons]
    rw [ih hp]
    unfold realizedLoss
    rw [Real.log_mul (ne_of_gt (hx x List.mem_cons_self)) (ne_of_gt (list_prod_pos hp))]
    ring

theorem equal_prior_excess_bound {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    realizedLoss (mixtureMass a b) - realizedLoss a ≤ Real.log 2 ∧
      realizedLoss (mixtureMass a b) - realizedLoss b ≤ Real.log 2 := by
  have ma : a/2 ≤ mixtureMass a b := by unfold mixtureMass; linarith
  have mb : b/2 ≤ mixtureMass a b := by unfold mixtureMass; linarith
  have lhs := Real.log_le_log (by positivity : 0 < a/2) ma
  have rhs := Real.log_le_log (by positivity : 0 < b/2) mb
  rw [Real.log_div (ne_of_gt ha) (by norm_num)] at lhs
  rw [Real.log_div (ne_of_gt hb) (by norm_num)] at rhs
  unfold realizedLoss
  exact ⟨by linarith only [lhs], by linarith only [rhs]⟩

/-- The equal-prior no-share predictor pays at most log two extra nats
    compared with either expert's realized loss on the same positive path. -/
theorem no_share_cumulative_excess_bound (xs : List (ℝ × ℝ)) (hx : PositivePath xs) :
    cumulativeLoss 1 1 xs - ((xs.map Prod.fst).map realizedLoss).sum ≤ Real.log 2 ∧
      cumulativeLoss 1 1 xs - ((xs.map Prod.snd).map realizedLoss).sum ≤ Real.log 2 := by
  rw [equal_prior_cumulative_loss xs hx,
    sum_realized_loss_is_product_loss _ (positive_fst hx),
    sum_realized_loss_is_product_loss _ (positive_snd hx)]
  exact equal_prior_excess_bound (list_prod_pos (positive_fst hx)) (list_prod_pos (positive_snd hx))

end KAM.AdaptiveForecastMixture
