import Population

noncomputable section
namespace Moments
open Finset
variable {X C : Type} [Fintype X] [Fintype C] [DecidableEq C]
variable (P : Law X) (r : X → ℝ) (context : X → C)

def indicators (x : X) (c : C) : ℝ := if context x = c then 1 else 0

def massAt (c : C) := ∑ x, if context x = c then P.p x else 0

def residualAt (c : C) :=
  (∑ x, if context x = c then P.p x * r x else 0) / massAt P context c

omit [Fintype C] in
theorem indicator_moment (c : C) :
    moment P.p r (indicators context) c =
      ∑ x, if context x = c then P.p x * r x else 0 := by
  simp [moment, indicators]

/-- Contexts are indexed by their positive-mass support. -/
theorem indicator_energy (h : ∀ c, 0 < massAt P context c) :
    independent P (score r (indicators context)) =
      ∑ c, (massAt P context c * residualAt P r context c) ^ 2 := by
  rw [fresh_pair]
  apply sum_congr rfl
  intro c _
  rw [indicator_moment, residualAt, mul_div_cancel₀ _ (h c).ne']

theorem indicator_zero (h : ∀ c, 0 < massAt P context c) :
    independent P (score r (indicators context)) = 0 ↔
      ∀ c, residualAt P r context c = 0 := by
  rw [fresh_zero]
  apply forall_congr'
  intro c
  rw [indicator_moment, residualAt, div_eq_zero_iff]
  simp [(h c).ne']

#print axioms indicator_moment
#print axioms indicator_energy
#print axioms indicator_zero

end Moments
