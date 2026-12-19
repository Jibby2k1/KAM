import Reader

noncomputable section
namespace Shortcut

theorem reversed_risk (ρ δ u c : ℝ) :
    brier (-ρ) δ u c = (1 / 4 - δ ^ 2) + (δ - u) ^ 2 + c ^ 2 +
      2 * ρ * (δ - u) * c := by
  rw [risk]
  ring

theorem missing_penalty (ρ δ u c : ℝ) :
    brier ρ δ u c = (1 / 4 - δ ^ 2) + direct ρ δ u c ^ 2 +
      (1 - ρ ^ 2) * c ^ 2 := by
  rw [risk, direct_formula]
  ring

theorem profile_risk (ρ δ u c : ℝ) :
    brier ρ δ u c = (1 / 4 - δ ^ 2) + (1 - ρ ^ 2) * (δ - u) ^ 2 +
      (c - ρ * (δ - u)) ^ 2 := by
  rw [risk]
  ring

theorem balanced_risk (ρ δ u c : ℝ) :
    (brier ρ δ u c + brier (-ρ) δ u c) / 2 =
      (1 / 4 - δ ^ 2) + (δ - u) ^ 2 + c ^ 2 := by
  rw [risk, reversed_risk]
  ring

theorem balanced_floor (ρ δ u c : ℝ) :
    (1 / 4 - δ ^ 2) ≤ (brier ρ δ u c + brier (-ρ) δ u c) / 2 := by
  rw [balanced_risk]
  linarith [sq_nonneg (δ - u), sq_nonneg c]

theorem balanced_equality (ρ δ u c : ℝ) :
    (brier ρ δ u c + brier (-ρ) δ u c) / 2 = (1 / 4 - δ ^ 2) ↔
      u = δ ∧ c = 0 := by
  rw [balanced_risk]
  constructor
  · intro h
    have hx : (δ - u) ^ 2 = 0 := by linarith [sq_nonneg (δ - u), sq_nonneg c]
    have hc : c ^ 2 = 0 := by linarith
    have hx' : δ - u = 0 := sq_eq_zero_iff.mp hx
    exact ⟨by linarith, sq_eq_zero_iff.mp hc⟩
  · rintro ⟨rfl, rfl⟩
    ring

theorem variance_positive {ρ : ℝ} (h : |ρ| < 1) : 0 < 1 - ρ ^ 2 := by
  obtain ⟨hl, hu⟩ := abs_lt.mp h
  have hp : 0 < (1 - ρ) * (1 + ρ) := mul_pos (by linarith) (by linarith)
  linarith

theorem identifiable {ρ : ℝ} (h : |ρ| < 1) (δ u c : ℝ) :
    partialMoment ρ δ u c = 0 ↔ u = δ := by
  rw [partial_formula, mul_eq_zero, or_iff_left (variance_positive h).ne', sub_eq_zero, eq_comm]

theorem partial_blind (ρ δ c : ℝ) :
    partialMoment ρ δ δ c = 0 ∧ brier ρ δ δ c = 1 / 4 - δ ^ 2 + c ^ 2 := by
  rw [partial_formula, risk]
  constructor <;> ring

theorem perfect_alias {ρ : ℝ} (h : |ρ| = 1) (δ u c : ℝ) :
    partialMoment ρ δ u c = 0 ∧
    brier ρ δ u c = 1 / 4 - δ ^ 2 + (δ - (u + ρ * c)) ^ 2 ∧
    brier (-ρ) δ u c = 1 / 4 - δ ^ 2 + (δ - (u - ρ * c)) ^ 2 := by
  have hr : ρ ^ 2 = 1 := by rw [← sq_abs, h, one_pow]
  rw [partial_formula, missing_penalty, missing_penalty (-ρ), neg_sq, hr,
    direct_formula, direct_formula]
  refine ⟨?_, ?_, ?_⟩ <;> ring

#print axioms reversed_risk
#print axioms missing_penalty
#print axioms profile_risk
#print axioms balanced_risk
#print axioms balanced_floor
#print axioms balanced_equality
#print axioms variance_positive
#print axioms identifiable
#print axioms partial_blind
#print axioms perfect_alias

end Shortcut
