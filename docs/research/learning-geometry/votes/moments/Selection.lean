import Robust

noncomputable section
namespace Gain
open Finset

theorem no_edit (m ε U : ℝ) (he : |m| ≤ ε) :
    safeStep m ε U = 0 ∧ guarantee m ε U = 0 := by
  obtain ⟨hl, hu⟩ := abs_le.mp he
  simp [safeStep, guarantee, shrink, step, value, not_lt.mpr hu, not_lt.mpr hl]

theorem normalized_formula (m ε U : ℝ) (he : 0 ≤ ε) :
    guarantee m ε U = 2 * max (|m| - ε) 0 ^ 2 / U := by
  rw [guarantee, value, ← sq_abs, shrink_magnitude m ε he]

/-- Comparison to the true moment, paying the uncertainty radius twice. -/
theorem direction_bound (m ε U M : ℝ) (hu : 0 < U) (he : |m - M| ≤ ε) :
    2 * max (|M| - 2 * ε) 0 ^ 2 / U ≤ guarantee m ε U := by
  have he' := (abs_nonneg _).trans he
  have ht := abs_add_le (M - m) m
  rw [sub_add_cancel, abs_sub_comm M m] at ht
  have h : max (|M| - 2 * ε) 0 ≤ max (|m| - ε) 0 :=
    max_le_max (by linarith) (le_refl _)
  rw [normalized_formula _ _ _ he']
  apply div_le_div_of_nonneg_right _ hu.le
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  exact (sq_le_sq₀ (le_max_right _ _) (le_max_right _ _)).mpr h

variable {I J : Type} [Fintype I]

def chosen (m ε U : J → ℝ) (j : J) : Prop :=
  ∀ k, guarantee (m k) (ε k) (U k) ≤ guarantee (m j) (ε j) (U j)

theorem exists_choice [Fintype J] [Nonempty J] (m ε U : J → ℝ) :
    ∃ j, chosen m ε U j := by
  obtain ⟨j, _, hj⟩ := univ.exists_max_image
    (fun k => guarantee (m k) (ε k) (U k)) univ_nonempty
  exact ⟨j, fun k => hj k (mem_univ _)⟩

theorem chosen_certificate (w q z : I → ℝ) (h : J → I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (m ε U : J → ℝ) (hu : ∀ j, 0 < U j)
    (hm : ∀ j, |m j - moment w q z (h j)| ≤ ε j)
    (hb : ∀ j, power w (h j) ≤ U j)
    (j : J) (hj : chosen m ε U j) (k : J) :
    guarantee (m k) (ε k) (U k) ≤
      saving w q z (h j) (safeStep (m j) (ε j) (U j)) :=
  (hj k).trans (safe_saving _ _ _ _ hw _ _ _ (hu j) (hm j) (hb j))

theorem chosen_vs_true (w q z : I → ℝ) (h : J → I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (m ε U : J → ℝ) (hu : ∀ j, 0 < U j)
    (hm : ∀ j, |m j - moment w q z (h j)| ≤ ε j)
    (hb : ∀ j, power w (h j) ≤ U j)
    (j : J) (hj : chosen m ε U j) (k : J) :
    2 * max (|moment w q z (h k)| - 2 * ε k) 0 ^ 2 / U k ≤
      saving w q z (h j) (safeStep (m j) (ε j) (U j)) :=
  (direction_bound _ _ _ _ (hu k) (hm k)).trans
    (chosen_certificate w q z h hw m ε U hu hm hb j hj k)

theorem chosen_positive (w q z : I → ℝ) (h : J → I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (m ε U : J → ℝ) (hu : ∀ j, 0 < U j)
    (hm : ∀ j, |m j - moment w q z (h j)| ≤ ε j)
    (hb : ∀ j, power w (h j) ≤ U j)
    (j : J) (hj : chosen m ε U j)
    (hs : ∃ k, ε k < |m k|) :
    0 < saving w q z (h j) (safeStep (m j) (ε j) (U j)) := by
  obtain ⟨k, hk⟩ := hs
  have he := (abs_nonneg _).trans (hm k)
  exact lt_of_lt_of_le ((guarantee_positive _ _ _ he (hu k)).mpr hk)
    (chosen_certificate w q z h hw m ε U hu hm hb j hj k)

#print axioms no_edit
#print axioms normalized_formula
#print axioms direction_bound
#print axioms exists_choice
#print axioms chosen_certificate
#print axioms chosen_vs_true
#print axioms chosen_positive

end Gain
