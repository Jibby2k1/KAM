import Steps

noncomputable section
namespace Gain

/-- Closest point to zero in the stated moment interval for a nonnegative radius. -/
def shrink (m ε : ℝ) := if ε < m then m - ε else if m < -ε then m + ε else 0
def safeStep (m ε U : ℝ) := step (shrink m ε) U
def guarantee (m ε U : ℝ) := value (shrink m ε) U

theorem shrink_feasible (m ε : ℝ) (he : 0 ≤ ε) : |m - shrink m ε| ≤ ε := by
  rw [abs_le]
  unfold shrink
  split_ifs <;> constructor <;> linarith

theorem shrink_magnitude (m ε : ℝ) (he : 0 ≤ ε) :
    |shrink m ε| = max (|m| - ε) 0 := by
  unfold shrink
  split_ifs with hp hn
  · rw [abs_of_pos (by linarith : 0 < m - ε), abs_of_pos (by linarith : 0 < m),
      max_eq_left (by linarith : 0 ≤ m - ε)]
  · rw [abs_of_neg (by linarith : m + ε < 0), abs_of_neg (by linarith : m < 0),
      max_eq_left (by linarith : 0 ≤ -m - ε)]
    ring
  · rw [abs_zero, max_eq_right (sub_nonpos.mpr (abs_le.mpr ⟨by linarith, by linarith⟩))]

theorem shrink_product (m ε M : ℝ) (h : |m - M| ≤ ε) :
    shrink m ε ^ 2 ≤ shrink m ε * M := by
  obtain ⟨hl, hu⟩ := abs_le.mp h
  unfold shrink
  split_ifs with hp hn
  · rw [sq]
    exact mul_le_mul_of_nonneg_left (by linarith) (by linarith)
  · rw [sq]
    exact mul_le_mul_of_nonpos_left (by linarith) (by linarith)
  · norm_num

theorem guarantee_positive (m ε U : ℝ) (he : 0 ≤ ε) (hu : 0 < U) :
    0 < guarantee m ε U ↔ ε < |m| := by
  unfold guarantee value
  rw [div_pos_iff_of_pos_right hu, mul_pos_iff_of_pos_left (by norm_num : (0 : ℝ) < 2),
      ← sq_abs, shrink_magnitude m ε he]
  have hh : 0 ≤ max (|m| - ε) 0 := le_max_right _ _
  have hs := sq_lt_sq₀ (le_refl (0 : ℝ)) hh
  rw [zero_pow (by decide : 2 ≠ 0)] at hs
  rw [hs]
  simp

theorem safe_lower (m ε U M B : ℝ) (hu : 0 < U)
    (hm : |m - M| ≤ ε) (hb : B ≤ U) :
    guarantee m ε U ≤ lower M B (safeStep m ε U) := by
  have ht : step (shrink m ε) U * shrink m ε ≤ step (shrink m ε) U * M := by
    unfold step
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div]
    exact div_le_div_of_nonneg_right (by linarith [shrink_product m ε M hm]) hu.le
  have hb' := mul_le_mul_of_nonneg_left hb (sq_nonneg (step (shrink m ε) U))
  unfold guarantee safeStep
  rw [← (lower_equality _ _ _ hu).mpr rfl]
  unfold lower
  linarith

/-- Sharpness concerns the quadratic bound over a rectangular uncertainty set. -/
theorem worst_case (m ε U t : ℝ) (he : 0 ≤ ε) (hu : 0 < U) :
    ∃ M B, |m - M| ≤ ε ∧ 0 < B ∧ B ≤ U ∧ lower M B t ≤ guarantee m ε U :=
  ⟨shrink m ε, U, shrink_feasible _ _ he, hu, le_rfl, best_lower _ _ _ hu⟩

theorem unique_robust_step (m ε U t : ℝ) (he : 0 ≤ ε) (hu : 0 < U) :
    (∀ M B, |m - M| ≤ ε → 0 < B → B ≤ U → guarantee m ε U ≤ lower M B t) ↔
    t = safeStep m ε U := by
  constructor
  · intro h
    have hlo := h (shrink m ε) U (shrink_feasible _ _ he) hu le_rfl
    exact (lower_equality _ _ _ hu).mp (le_antisymm (best_lower _ _ _ hu) hlo)
  · rintro rfl M B hm _ hb
    exact safe_lower m ε U M B hu hm hb

theorem combined_radius (m source target ε Δ : ℝ)
    (he : |m - source| ≤ ε) (hd : |source - target| ≤ Δ) :
    |m - target| ≤ ε + Δ := by
  have h := abs_add_le (m - source) (source - target)
  rw [sub_add_sub_cancel] at h
  exact h.trans (add_le_add he hd)

variable {I : Type} [Fintype I]

theorem safe_saving (w q z h : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (m ε U : ℝ) (hu : 0 < U) (hm : |m - moment w q z h| ≤ ε) (hb : power w h ≤ U) :
    guarantee m ε U ≤ saving w q z h (safeStep m ε U) :=
  (safe_lower _ _ _ _ _ hu hm hb).trans (saving_bounds w q z h _ hw).1

theorem transfer_saving (w q z h : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (m source ε Δ U : ℝ) (hu : 0 < U) (he : |m - source| ≤ ε)
    (hd : |source - moment w q z h| ≤ Δ) (hb : power w h ≤ U) :
    guarantee m (ε + Δ) U ≤ saving w q z h (safeStep m (ε + Δ) U) :=
  safe_saving _ _ _ _ hw _ _ _ hu (combined_radius _ _ _ _ _ he hd) hb

#print axioms shrink_feasible
#print axioms shrink_magnitude
#print axioms shrink_product
#print axioms guarantee_positive
#print axioms safe_lower
#print axioms worst_case
#print axioms unique_robust_step
#print axioms combined_radius
#print axioms safe_saving
#print axioms transfer_saving

end Gain
