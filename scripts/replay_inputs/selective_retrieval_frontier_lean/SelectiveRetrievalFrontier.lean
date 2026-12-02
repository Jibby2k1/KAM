import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Finite exact selective retrieval with randomized acceptance per observation. -/

noncomputable section

namespace KAM.SelectiveRetrievalFrontier

open scoped BigOperators

variable {ι : Type*} [Fintype ι]

def coverage (mass accept : ι → ℝ) : ℝ :=
  ∑ i, mass i * accept i

def success (mass posterior accept : ι → ℝ) : ℝ :=
  ∑ i, mass i * posterior i * accept i

def residual (mass posterior : ι → ℝ) (threshold : ℝ) : ℝ :=
  ∑ i, mass i * max (posterior i - threshold) 0

def thresholdAccept (threshold tieRate : ℝ) (posterior : ι → ℝ) : ι → ℝ :=
  fun i => if threshold < posterior i then 1 else if posterior i = threshold then tieRate else 0

def aboveMass (mass posterior : ι → ℝ) (threshold : ℝ) : ℝ :=
  ∑ i, if threshold < posterior i then mass i else 0

def tieMass (mass posterior : ι → ℝ) (threshold : ℝ) : ℝ :=
  ∑ i, if posterior i = threshold then mass i else 0

omit [Fintype ι] in
theorem threshold_accept_bounds (t ρ : ℝ) (p : ι → ℝ) (i : ι)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ ≤ 1) :
    0 ≤ thresholdAccept t ρ p i ∧ thresholdAccept t ρ p i ≤ 1 := by
  unfold thresholdAccept
  split
  · constructor <;> norm_num
  · split
    · exact ⟨hρ₀, hρ₁⟩
    · constructor <;> norm_num

theorem score_minus_price (w p a : ι → ℝ) (t : ℝ) :
    success w p a - t * coverage w a = ∑ i, w i * (p i - t) * a i := by
  unfold success coverage
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem cell_price_upper (w p a t : ℝ) (hw : 0 ≤ w) (ha₀ : 0 ≤ a) (ha₁ : a ≤ 1) :
    w * (p-t) * a ≤ w * max (p-t) 0 := by
  by_cases h : 0 ≤ p-t
  · rw [max_eq_left h]
    exact mul_le_of_le_one_right (mul_nonneg hw h) ha₁
  · have hp : p-t ≤ 0 := le_of_lt (lt_of_not_ge h)
    rw [max_eq_right hp, mul_zero]
    exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos hw hp) ha₀

omit [Fintype ι] in
theorem threshold_cell_attains (w t ρ : ℝ) (p : ι → ℝ) (i : ι) :
    w * (p i-t) * thresholdAccept t ρ p i = w * max (p i-t) 0 := by
  by_cases hp : t < p i
  · simp [thresholdAccept, hp, max_eq_left (sub_nonneg.mpr hp.le)]
  · by_cases hq : p i = t
    · simp [thresholdAccept, hq]
    · have hh : p i - t ≤ 0 := sub_nonpos.mpr (le_of_not_gt hp)
      simp [thresholdAccept, hp, hq, max_eq_right hh]

theorem priced_upper (w p a : ι → ℝ) (t : ℝ)
    (hw : ∀ i, 0 ≤ w i) (ha₀ : ∀ i, 0 ≤ a i) (ha₁ : ∀ i, a i ≤ 1) :
    success w p a - t * coverage w a ≤ residual w p t := by
  rw [score_minus_price]
  exact Finset.sum_le_sum fun i _ => cell_price_upper (w i) (p i) (a i) t (hw i) (ha₀ i) (ha₁ i)

theorem threshold_priced_exact (w p : ι → ℝ) (t ρ : ℝ) :
    success w p (thresholdAccept t ρ p) - t * coverage w (thresholdAccept t ρ p) =
      residual w p t := by
  rw [score_minus_price]
  apply Finset.sum_congr rfl
  intro i _
  exact threshold_cell_attains (w i) t ρ p i

theorem threshold_coverage (w p : ι → ℝ) (t ρ : ℝ) :
    coverage w (thresholdAccept t ρ p) = aboveMass w p t + ρ * tieMass w p t := by
  unfold coverage aboveMass tieMass
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : t < p i
  · have he : p i ≠ t := ne_of_gt h
    simp [thresholdAccept, h, he]
  · by_cases he : p i = t
    · simp [thresholdAccept, he, mul_comm]
    · simp [thresholdAccept, h, he]

theorem tie_mass_nonnegative (w p : ι → ℝ) (t : ℝ) (hw : ∀ i, 0 ≤ w i) :
    0 ≤ tieMass w p t := by
  exact Finset.sum_nonneg fun i _ => by
    split
    · exact hw i
    · exact le_rfl

theorem attainable_target (w p : ι → ℝ) (t target : ℝ) (hw : ∀ i, 0 ≤ w i)
    (hl : aboveMass w p t ≤ target) (hu : target ≤ aboveMass w p t + tieMass w p t) :
    ∃ ρ, 0 ≤ ρ ∧ ρ ≤ 1 ∧ coverage w (thresholdAccept t ρ p) = target := by
  by_cases h : tieMass w p t = 0
  · refine ⟨0, le_rfl, by norm_num, ?_⟩
    rw [threshold_coverage, h]
    linarith
  · have hpos : 0 < tieMass w p t :=
      lt_of_le_of_ne (tie_mass_nonnegative w p t hw) (Ne.symm h)
    let ρ := (target - aboveMass w p t) / tieMass w p t
    refine ⟨ρ, div_nonneg (sub_nonneg.mpr hl) hpos.le, ?_, ?_⟩
    · apply (div_le_iff₀ hpos).2
      linarith
    · rw [threshold_coverage]
      dsimp [ρ]
      calc
        aboveMass w p t + (target - aboveMass w p t) / tieMass w p t * tieMass w p t =
            aboveMass w p t + (target - aboveMass w p t) := by
          rw [div_mul_cancel₀ _ h]
        _ = target := by ring

theorem exact_frontier_at_target (w p : ι → ℝ) (t target : ℝ) (hw : ∀ i, 0 ≤ w i)
    (hl : aboveMass w p t ≤ target) (hu : target ≤ aboveMass w p t + tieMass w p t) :
    ∃ a : ι → ℝ, (∀ i, 0 ≤ a i ∧ a i ≤ 1) ∧ coverage w a = target ∧
      success w p a = t * target + residual w p t ∧
      ∀ b : ι → ℝ, (∀ i, 0 ≤ b i ∧ b i ≤ 1) → coverage w b = target →
        success w p b ≤ success w p a := by
  obtain ⟨ρ,h₀,h₁,hc⟩ := attainable_target w p t target hw hl hu
  let a := thresholdAccept t ρ p
  have hval := threshold_priced_exact w p t ρ
  change success w p a - t * coverage w a = _ at hval
  have hca : coverage w a = target := hc
  have hs : success w p a = t * target + residual w p t := by
    rw [hca] at hval
    linarith
  refine ⟨a, fun i => threshold_accept_bounds t ρ p i h₀ h₁, hca, hs, ?_⟩
  intro b hb hc'
  have h := priced_upper w p b t hw (fun i => (hb i).1) (fun i => (hb i).2)
  rw [hs]
  rw [hc'] at h
  linarith

theorem conditional_accuracy_optimal (w p a b : ι → ℝ) (target : ℝ)
    (hp : 0 < target) (ha : coverage w a = target) (hb : coverage w b = target)
    (h : success w p b ≤ success w p a) :
    success w p b / coverage w b ≤ success w p a / coverage w a := by
  rw [ha, hb]
  exact div_le_div_of_nonneg_right h hp.le

end KAM.SelectiveRetrievalFrontier
