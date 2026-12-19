import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Data.Finset.Prod

noncomputable section
namespace Shortcut

def sign (b : Bool) : ℝ := if b then 1 else -1
def label (b : Bool) : ℝ := if b then 1 else 0

def prior (ρ : ℝ) (a b c : Bool) : ℝ :=
  (1 / 4) * ((1 + ρ * (sign a * sign b) * sign c) / 2)

def atom (ρ δ : ℝ) (a b c y : Bool) : ℝ :=
  prior ρ a b c * (1 / 2 + δ * (sign a * sign b) * sign y)

theorem prior_nonnegative {ρ : ℝ} (hr : |ρ| ≤ 1) (a b c : Bool) :
    0 ≤ prior ρ a b c := by
  obtain ⟨hl, hu⟩ := abs_le.mp hr
  cases a <;> cases b <;> cases c <;> norm_num [prior, sign] <;> linarith

theorem atom_nonnegative {ρ δ : ℝ} (hr : |ρ| ≤ 1) (hd : |δ| ≤ 1 / 2)
    (a b c y : Bool) : 0 ≤ atom ρ δ a b c y := by
  apply mul_nonneg (prior_nonnegative hr a b c)
  obtain ⟨hl, hu⟩ := abs_le.mp hd
  cases a <;> cases b <;> cases y <;> norm_num [sign] <;> linarith

theorem context_mass (ρ δ : ℝ) (a b c : Bool) :
    ∑ y, atom ρ δ a b c y = prior ρ a b c := by
  simp only [Fintype.sum_bool, atom, sign, if_true, Bool.false_eq_true, if_false]
  ring

theorem fair_pair (ρ δ : ℝ) (a b : Bool) :
    ∑ c, ∑ y, atom ρ δ a b c y = 1 / 4 := by
  simp only [context_mass]
  simp only [Fintype.sum_bool, prior, sign, if_true, Bool.false_eq_true, if_false]
  ring

theorem total_mass (ρ δ : ℝ) :
    ∑ a, ∑ b, ∑ c, ∑ y, atom ρ δ a b c y = 1 := by
  simp only [fair_pair]
  norm_num [Fintype.sum_bool]

/-- Multiplication by context mass avoids conditional probabilities at null contexts. -/
theorem conditional_mean (ρ δ : ℝ) (a b c : Bool) :
    ∑ y, atom ρ δ a b c y * (label y - 1 / 2) =
      prior ρ a b c * (δ * (sign a * sign b)) := by
  simp only [Fintype.sum_bool, atom, sign, label, if_true, Bool.false_eq_true, if_false]
  ring

def mean (ρ δ : ℝ) (f : ℝ → ℝ → ℝ → ℝ) : ℝ :=
  ∑ a, ∑ b, ∑ c, ∑ y, atom ρ δ a b c y * f (sign a * sign b) (sign c) (label y)

def cell (ρ δ : ℝ) (f : ℝ → ℝ → ℝ → ℝ) (s t : ℝ) : ℝ :=
  (1 + ρ * s * t) / 4 * ((1 / 2 + δ * s) * f s t 1 + (1 / 2 - δ * s) * f s t 0)

theorem four_cells (ρ δ : ℝ) (f : ℝ → ℝ → ℝ → ℝ) :
    mean ρ δ f =
    cell ρ δ f 1 1 + cell ρ δ f 1 (-1) + cell ρ δ f (-1) 1 + cell ρ δ f (-1) (-1) := by
  simp [mean, cell, atom, prior, sign, label]
  ring

theorem symmetry (ρ δ : ℝ) :
    mean ρ δ (fun s _ _ => s) = 0 ∧ mean ρ δ (fun _ t _ => t) = 0 ∧
    mean ρ δ (fun _ _ y => y) = 1 / 2 ∧ mean ρ δ (fun s t _ => s * t) = ρ := by
  simp only [four_cells, cell]
  constructor
  · ring
  constructor
  · ring
  constructor <;> ring

#print axioms prior_nonnegative
#print axioms atom_nonnegative
#print axioms context_mass
#print axioms fair_pair
#print axioms total_mass
#print axioms conditional_mean
#print axioms four_cells
#print axioms symmetry

end Shortcut
