import Geometry

noncomputable section
namespace Shortcut

/-- At fixed u, test harm equals direct training gain plus a nonnegative penalty. -/
theorem exact_reversal (ρ δ u c : ℝ) :
    brier (-ρ) δ u c - brier (-ρ) δ u 0 =
      (direct ρ δ u 0 ^ 2 - direct ρ δ u c ^ 2) + (1 + ρ ^ 2) * c ^ 2 := by
  rw [risk, risk, direct_formula, direct_formula]
  ring

theorem shortcut_hurts {ρ δ u c : ℝ} (h : direct ρ δ u c ^ 2 < direct ρ δ u 0 ^ 2) :
    brier (-ρ) δ u 0 < brier (-ρ) δ u c := by
  have hp : 0 ≤ (1 + ρ ^ 2) * c ^ 2 :=
    mul_nonneg (add_nonneg zero_le_one (sq_nonneg _)) (sq_nonneg _)
  linarith [exact_reversal ρ δ u c]

theorem partial_unchanged (ρ δ u c : ℝ) :
    partialMoment ρ δ u c = partialMoment ρ δ u 0 := by
  rw [partial_formula, partial_formula]

/-- The Brier-optimal c given u, provided it is feasible. -/
theorem optimal_change (ρ δ u c : ℝ) :
    brier ρ δ u c - brier ρ δ u (ρ * (δ - u)) = (c - ρ * (δ - u)) ^ 2 := by
  rw [profile_risk, profile_risk]
  ring

theorem optimal_gains (ρ δ u : ℝ) :
    let t := ρ * (δ - u)
    direct ρ δ u 0 ^ 2 - direct ρ δ u t ^ 2 = (2 - ρ ^ 2) * t ^ 2 ∧
    brier ρ δ u 0 - brier ρ δ u t = t ^ 2 ∧
    brier (-ρ) δ u t - brier (-ρ) δ u 0 = 3 * t ^ 2 := by
  simp only [direct_formula, risk]
  refine ⟨?_, ?_, ?_⟩ <;> ring

theorem feasible_shortcut {ρ δ : ℝ} (hr : |ρ| ≤ 1) (hd : |δ| ≤ 1 / 2)
    (h : ρ * δ ≠ 0) :
    |(0 : ℝ)| + |ρ * δ| ≤ 1 / 2 ∧
    direct ρ δ 0 (ρ * δ) ^ 2 < direct ρ δ 0 0 ^ 2 ∧
    brier ρ δ 0 (ρ * δ) < brier ρ δ 0 0 ∧
    brier (-ρ) δ 0 0 < brier (-ρ) δ 0 (ρ * δ) ∧
    partialMoment ρ δ 0 (ρ * δ) = partialMoment ρ δ 0 0 := by
  have hfeas : |(0 : ℝ)| + |ρ * δ| ≤ 1 / 2 := by
    rw [abs_zero, zero_add, abs_mul]
    simpa using mul_le_mul hr hd (abs_nonneg δ) zero_le_one
  have hr' : ρ ^ 2 ≤ 1 := by
    have hn := mul_le_mul hr hr (abs_nonneg ρ) zero_le_one
    simpa only [← sq, sq_abs, one_pow] using hn
  have ht := sq_pos_of_ne_zero h
  have hp : 0 < (2 - ρ ^ 2) * (ρ * δ) ^ 2 := mul_pos (by linarith) ht
  have e := optimal_gains ρ δ 0
  simp only [sub_zero] at e
  obtain ⟨hm, htr, hte⟩ := e
  exact ⟨hfeas, by linarith, by linarith, by linarith, partial_unchanged _ _ _ _⟩

/-- Test correlation can vanish or reverse with a different magnitude. -/
theorem scaled_reversal (k ρ δ u c : ℝ) :
    brier (-(k * ρ)) δ u c - brier (-(k * ρ)) δ u 0 =
      k * (direct ρ δ u 0 ^ 2 - direct ρ δ u c ^ 2) +
        (1 + k * ρ ^ 2) * c ^ 2 := by
  rw [risk, risk, direct_formula, direct_formula]
  ring

theorem scaled_harm {k ρ δ u c : ℝ} (hk : 0 ≤ k)
    (h : direct ρ δ u c ^ 2 < direct ρ δ u 0 ^ 2) :
    c ^ 2 ≤ brier (-(k * ρ)) δ u c - brier (-(k * ρ)) δ u 0 := by
  rw [scaled_reversal]
  have hgain := mul_nonneg hk (sub_nonneg.mpr h.le)
  have hmore := mul_nonneg (mul_nonneg hk (sq_nonneg ρ)) (sq_nonneg c)
  linarith

#print axioms exact_reversal
#print axioms shortcut_hurts
#print axioms partial_unchanged
#print axioms optimal_change
#print axioms optimal_gains
#print axioms feasible_shortcut
#print axioms scaled_reversal
#print axioms scaled_harm

end Shortcut
