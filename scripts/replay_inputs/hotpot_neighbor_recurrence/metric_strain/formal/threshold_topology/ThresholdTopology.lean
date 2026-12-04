import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.Sum
import Mathlib.Data.Real.Archimedean
import Mathlib.Logic.Relation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped BigOperators

/-!
Two labelled clusters stay at 0 and 4 while one probe moves from 1 to 2.
A strict threshold of 3/2 sees a connectivity change. Squared distance
error is measured on the actual complete set of labelled unordered pairs.
-/

namespace KAM.ThresholdTopology

/-- Left labels, right labels, and the unique probe. -/
abbrev Site (n : ℕ) := Fin n ⊕ (Fin n ⊕ Unit)

def leftSite {n : ℕ} (i : Fin n) : Site n := .inl i
def rightSite {n : ℕ} (i : Fin n) : Site n := .inr (.inl i)
def probe {n : ℕ} : Site n := .inr (.inr ())

def coordinate {n : ℕ} (late : Bool) : Site n → ℝ
  | .inl _ => 0
  | .inr (.inl _) => 4
  | .inr (.inr _) => if late then 2 else 1

def separation {n : ℕ} (late : Bool) (x y : Site n) : ℝ :=
  |coordinate late x - coordinate late y|

inductive Region where
  | left | right | probe
  deriving DecidableEq

def region {n : ℕ} : Site n → Region
  | .inl _ => .left
  | .inr (.inl _) => .right
  | .inr (.inr _) => .probe

def earlyRegion {n : ℕ} (x : Site n) : Bool := decide (region x = .right)

def Adjacent {n : ℕ} (late : Bool) (x y : Site n) : Prop :=
  x ≠ y ∧ separation late x y < (3 / 2 : ℝ)

theorem adjacent_early_iff {n : ℕ} (x y : Site n) :
    Adjacent false x y ↔ x ≠ y ∧ earlyRegion x = earlyRegion y := by
  rcases x with i | (i | u) <;> rcases y with j | (j | v) <;>
    norm_num [Adjacent, separation, coordinate, earlyRegion, region] <;> simp

theorem adjacent_late_iff {n : ℕ} (x y : Site n) :
    Adjacent true x y ↔ x ≠ y ∧ region x = region y := by
  rcases x with i | (i | u) <;> rcases y with j | (j | v) <;>
    norm_num [Adjacent, separation, coordinate, region] <;> simp

theorem zero_separation_iff {n : ℕ} (late : Bool) (x y : Site n) :
    separation late x y = 0 ↔ region x = region y := by
  cases late <;> rcases x with i | (i | u) <;> rcases y with j | (j | v) <;>
    norm_num [separation, coordinate, region] <;> simp

/-- Every stationary site's full distance ranking, including ties, is
unchanged. A fixed label tie-break therefore preserves every ranked neighbor. -/
theorem stationary_distance_preorder {n : ℕ} (x y z : Site n) (fixed : region x ≠ .probe) :
    separation false x y ≤ separation false x z ↔
      separation true x y ≤ separation true x z := by
  rcases x with i | (i | u)
  · rcases y with j | (j | v) <;> rcases z with k | (k | w) <;>
      norm_num [separation, coordinate]
  · rcases y with j | (j | v) <;> rcases z with k | (k | w) <;>
      norm_num [separation, coordinate]
  · exact (fixed rfl).elim

private theorem connected_by_labels {A B : Type*} (adj : A → A → Prop) (label : A → B)
    (exactAdj : ∀ x y, adj x y ↔ x ≠ y ∧ label x = label y) (x y : A) :
    Relation.ReflTransGen adj x y ↔ label x = label y := by
  constructor
  · intro path
    induction path with
    | refl => rfl
    | tail _ step prior => exact prior.trans ((exactAdj _ _).1 step).2
  · intro equalLabel
    by_cases equalSite : x = y
    · subst y
      exact .refl
    · exact Relation.ReflTransGen.single ((exactAdj x y).2 ⟨equalSite, equalLabel⟩)

theorem connected_early_iff {n : ℕ} (x y : Site n) :
    Relation.ReflTransGen (Adjacent false) x y ↔ earlyRegion x = earlyRegion y :=
  connected_by_labels (Adjacent false) earlyRegion adjacent_early_iff x y

theorem connected_late_iff {n : ℕ} (x y : Site n) :
    Relation.ReflTransGen (Adjacent true) x y ↔ region x = region y :=
  connected_by_labels (Adjacent true) region adjacent_late_iff x y

/-- There are two represented components early and three late whenever these
left, right and probe representatives are all present, that is, when n > 0. -/
theorem representatives_change {n : ℕ} (i j : Fin n) :
    Relation.ReflTransGen (Adjacent false) (leftSite i) probe ∧
    ¬Relation.ReflTransGen (Adjacent false) (leftSite i) (rightSite j) ∧
    ¬Relation.ReflTransGen (Adjacent false) probe (rightSite j) ∧
    ¬Relation.ReflTransGen (Adjacent true) (leftSite i) probe ∧
    ¬Relation.ReflTransGen (Adjacent true) (leftSite i) (rightSite j) ∧
    ¬Relation.ReflTransGen (Adjacent true) probe (rightSite j) := by
  simp [connected_early_iff, connected_late_iff, earlyRegion, region, leftSite, rightSite, probe]

/-- Each unordered pair is counted by its two orientations. Diagonal terms
vanish in each quadratic statistic. -/
noncomputable def squaredError (n : ℕ) : ℝ :=
  (∑ x : Site n, ∑ y : Site n, (separation true x y - separation false x y) ^ 2) / 2

noncomputable def lateEnergy (n : ℕ) : ℝ :=
  (∑ x : Site n, ∑ y : Site n, separation true x y ^ 2) / 2

theorem squared_error_eq (n : ℕ) : squaredError n = 2 * (n : ℝ) := by
  simp only [squaredError, Fintype.sum_sum_type]
  norm_num [separation, coordinate, Finset.sum_const, nsmul_eq_mul]
  ring

theorem late_energy_eq (n : ℕ) : lateEnergy n = 16 * (n : ℝ) ^ 2 + 8 * (n : ℝ) := by
  simp only [lateEnergy, Fintype.sum_sum_type]
  norm_num [separation, coordinate, Finset.sum_const, nsmul_eq_mul]
  ring

theorem relative_squared_ratio (n : ℕ) (positive : 0 < n) :
    squaredError n / lateEnergy n = 1 / (8 * (n : ℝ) + 4) := by
  rw [squared_error_eq, late_energy_eq]
  have hn : 0 < (n : ℝ) := by exact_mod_cast positive
  have h₁ : (16 * (n : ℝ) ^ 2 + 8 * (n : ℝ)) ≠ 0 := by positivity
  have h₂ : (8 * (n : ℝ) + 4) ≠ 0 := by positivity
  field_simp
  ring

/-- The observed relative squared distortion eventually lies below every
positive tolerance while the threshold components continue to disagree. -/
theorem relative_squared_ratio_eventually_small (ε : ℝ) (positive : 0 < ε) :
    ∃ N : ℕ, ∀ n : ℕ, N ≤ n → 0 < n ∧ squaredError n / lateEnergy n < ε := by
  obtain ⟨N, bound⟩ := exists_nat_gt (1 / ε)
  refine ⟨max 1 N, ?_⟩
  intro n nlarge
  have hN : N ≤ n := (le_max_right 1 N).trans nlarge
  have hn : 0 < n := (le_max_left 1 N).trans nlarge
  have hreal : (N : ℝ) ≤ n := by exact_mod_cast hN
  have hbig : 1 / ε < 8 * (n : ℝ) + 4 := by
    have nonnegative : 0 ≤ (n : ℝ) := by positivity
    linarith [bound.trans_le hreal]
  refine ⟨hn, ?_⟩
  rw [relative_squared_ratio n hn, div_lt_iff₀ (by positivity)]
  have one : (1 / ε) * ε = 1 := div_mul_cancel₀ 1 (ne_of_gt positive)
  rw [←one, mul_comm ε]
  exact mul_lt_mul_of_pos_right hbig positive

#print axioms adjacent_early_iff
#print axioms adjacent_late_iff
#print axioms zero_separation_iff
#print axioms stationary_distance_preorder
#print axioms connected_early_iff
#print axioms connected_late_iff
#print axioms representatives_change
#print axioms squared_error_eq
#print axioms late_energy_eq
#print axioms relative_squared_ratio
#print axioms relative_squared_ratio_eventually_small

end KAM.ThresholdTopology
