import Reversal

noncomputable section
namespace Shortcut

/-- The projection coefficient a need not be the actual correlation ρ. -/
def projected (a ρ δ u c : ℝ) :=
  mean ρ δ (fun s t y => (y - reader u c s t) * (s - a * t))

theorem projection_mismatch (a ρ δ u c : ℝ) :
    projected a ρ δ u c = (δ - u) * (1 - ρ * a) + (a - ρ) * c := by
  rw [projected, four_cells]
  unfold cell reader
  ring

theorem frozen_projection (ρ δ u c : ℝ) :
    projected ρ (-ρ) δ u c = (δ - u) * (1 + ρ ^ 2) + 2 * ρ * c := by
  rw [projection_mismatch]
  ring

theorem normalized_partial {ρ : ℝ} (h : |ρ| < 1) (δ u c : ℝ) :
    partialMoment ρ δ u c / (1 - ρ ^ 2) = δ - u := by
  rw [partial_formula, mul_div_cancel_right₀ _ (variance_positive h).ne']

theorem paired_direct (ρ δ u c : ℝ) :
    (direct ρ δ u c ^ 2 + direct (-ρ) δ u c ^ 2) / 2 =
    (δ - u) ^ 2 + ρ ^ 2 * c ^ 2 := by
  rw [direct_formula, direct_formula]
  ring

theorem two_environments {ρ : ℝ} (h : ρ ≠ 0) (δ u c : ℝ) :
    direct ρ δ u c = 0 ∧ direct (-ρ) δ u c = 0 ↔ u = δ ∧ c = 0 := by
  rw [direct_formula, direct_formula]
  constructor
  · rintro ⟨hp, hn⟩
    have hzero : ρ * c = 0 := by linarith
    exact ⟨by linarith, (mul_eq_zero.mp hzero).resolve_left h⟩
  · rintro ⟨rfl, rfl⟩
    constructor <;> ring

/-- A reader with zero weight on U reaches exactly zero direct training moment. -/
theorem worked_example :
    let ρ := (4 / 5 : ℝ)
    let δ := (1 / 5 : ℝ)
    let c := (1 / 4 : ℝ)
    |ρ| < 1 ∧ |δ| < 1 / 2 ∧ |(0 : ℝ)| + |c| < 1 / 2 ∧
    direct ρ δ 0 0 ^ 2 = 1 / 25 ∧ direct ρ δ 0 c ^ 2 = 0 ∧
    partialMoment ρ δ 0 c = 9 / 125 ∧
    brier ρ δ 0 0 = 1 / 4 ∧ brier (-ρ) δ 0 0 = 1 / 4 ∧
    brier ρ δ 0 c = 93 / 400 ∧ brier (-ρ) δ 0 c = 157 / 400 ∧
    brier ρ δ δ 0 = 21 / 100 ∧ brier (-ρ) δ δ 0 = 21 / 100 := by
  norm_num [direct_formula, partial_formula, risk, abs_lt]

#print axioms projection_mismatch
#print axioms frozen_projection
#print axioms normalized_partial
#print axioms paired_direct
#print axioms two_environments
#print axioms worked_example

end Shortcut
