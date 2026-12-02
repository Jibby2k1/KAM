import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact score interventions on two ranked lists with the same original key inventory. -/
namespace KAM.CenterDirectionFactorial

open Finset
open scoped BigOperators

noncomputable section

variable {Key Trial : Type*}

structure Scores (Key : Type*) where
  first : Key → ℝ
  second : Key → ℝ

def center (s : Scores Key) (k : Key) : ℝ := (s.first k + s.second k) / 2

def halfDirection (s : Scores Key) (k : Key) : ℝ := (s.first k - s.second k) / 2

def hybrid (c d : Key → ℝ) : Scores Key := ⟨fun k => c k + d k, fun k => c k - d k⟩

def contrast (f : Key → ℝ) (a b : Key) : ℝ := f a - f b

def firstMargin (s : Scores Key) (a b : Key) : ℝ := contrast s.first a b

def secondMargin (s : Scores Key) (a b : Key) : ℝ := contrast s.second b a

def Strict (paired : Key → Key → Prop) (s : Scores Key) : Prop :=
  ∀ a b, paired a b → 0 < firstMargin s a b ∧ 0 < secondMargin s a b

/-- The two fields give unique coordinates for the two original query scores. -/
theorem exact_coordinates (s : Scores Key) (c d : Key → ℝ) :
    hybrid (center s) (halfDirection s) = s ∧
    center (hybrid c d) = c ∧ halfDirection (hybrid c d) = d := by
  constructor
  · cases s with
    | mk first second =>
      have h₁ : (fun k => (first k + second k) / 2 + (first k - second k) / 2) = first := by
        funext k
        ring
      have h₂ : (fun k => (first k + second k) / 2 - (first k - second k) / 2) = second := by
        funext k
        ring
      unfold hybrid center halfDirection
      dsimp only
      rw [h₁, h₂]
  · constructor <;> funext k <;> simp only [hybrid, center, halfDirection] <;> ring

/-- The center adds on one side and subtracts on the other. -/
theorem mixed_margins (c d : Key → ℝ) (a b : Key) :
    firstMargin (hybrid c d) a b = contrast d a b + contrast c a b ∧
    secondMargin (hybrid c d) a b = contrast d a b - contrast c a b := by
  constructor <;> simp only [firstMargin, secondMargin, hybrid, contrast] <;> ring

/-- Separate score-field constants are unidentifiable from any within-query rank margin. -/
theorem gauge_invariance (c d : Key → ℝ) (a b : Key) (x y : ℝ) :
    firstMargin (hybrid (fun k => c k + x) (fun k => d k + y)) a b = firstMargin (hybrid c d) a b ∧
    secondMargin (hybrid (fun k => c k + x) (fun k => d k + y)) a b = secondMargin (hybrid c d) a b := by
  constructor <;> simp only [firstMargin, secondMargin, hybrid, contrast] <;> ring

/-- The center-only contrast shift is opposite across the two margins. -/
theorem center_swap_effect (c₀ c₁ d : Key → ℝ) (a b : Key) :
    firstMargin (hybrid c₁ d) a b - firstMargin (hybrid c₀ d) a b = contrast (fun k => c₁ k - c₀ k) a b ∧
    secondMargin (hybrid c₁ d) a b - secondMargin (hybrid c₀ d) a b = -contrast (fun k => c₁ k - c₀ k) a b := by
  constructor <;> simp only [firstMargin, secondMargin, hybrid, contrast] <;> ring

/-- The direction-only contrast shift is the same across the two margins. -/
theorem direction_swap_effect (c d₀ d₁ : Key → ℝ) (a b : Key) :
    firstMargin (hybrid c d₁) a b - firstMargin (hybrid c d₀) a b = contrast (fun k => d₁ k - d₀ k) a b ∧
    secondMargin (hybrid c d₁) a b - secondMargin (hybrid c d₀) a b = contrast (fun k => d₁ k - d₀ k) a b := by
  constructor <;> simp only [firstMargin, secondMargin, hybrid, contrast] <;> ring

/-- Every exclusive comparison must fit under its own center threshold. -/
theorem strict_iff_all_thresholds (paired : Key → Key → Prop) (c d : Key → ℝ) :
    Strict paired (hybrid c d) ↔ ∀ a b, paired a b → |contrast c a b| < contrast d a b := by
  constructor
  · intro h a b hab
    have z := h a b hab
    rw [(mixed_margins c d a b).1, (mixed_margins c d a b).2] at z
    exact abs_lt.mpr ⟨by linarith [z.1], by linarith [z.2]⟩
  · intro h a b hab
    obtain ⟨h₁, h₂⟩ := abs_lt.mp (h a b hab)
    rw [(mixed_margins c d a b).1, (mixed_margins c d a b).2]
    exact ⟨by linarith, by linarith⟩

/-- A nonpositive required direction obstructs every center, including a transplanted one. -/
theorem nonpositive_direction_obstruction (paired : Key → Key → Prop) (d : Key → ℝ)
    (a b : Key) (hab : paired a b) (hbad : contrast d a b ≤ 0) :
    ∀ c : Key → ℝ, ¬ Strict paired (hybrid c d) := by
  intro c h
  have good := (strict_iff_all_thresholds paired c d).mp h a b hab
  exact (not_lt_of_ge hbad) (lt_of_le_of_lt (abs_nonneg _) good)

/-- Pointwise contrast dominance guarantees no strict outcome loss. -/
theorem improvement_under_contrast_dominance (paired : Key → Key → Prop) (c₀ d₀ c₁ d₁ : Key → ℝ)
    (hc : ∀ a b, paired a b → |contrast c₁ a b| ≤ |contrast c₀ a b|)
    (hd : ∀ a b, paired a b → contrast d₀ a b ≤ contrast d₁ a b)
    (hpass : Strict paired (hybrid c₀ d₀)) : Strict paired (hybrid c₁ d₁) := by
  apply (strict_iff_all_thresholds paired c₁ d₁).mpr
  intro a b hab
  exact lt_of_lt_of_le (lt_of_le_of_lt (hc a b hab)
    ((strict_iff_all_thresholds paired c₀ d₀).mp hpass a b hab)) (hd a b hab)

def cell (s₀ s₁ : Scores Key) (r t : Bool) : Scores Key :=
  hybrid (center (if r then s₁ else s₀)) (halfDirection (if t then s₁ else s₀))

/-- The registered two diagonal cells are native, and each off-diagonal field is isolated. -/
theorem cell_observability (s₀ s₁ : Scores Key) :
    cell s₀ s₁ false false = s₀ ∧ cell s₀ s₁ true true = s₁ ∧
    center (cell s₀ s₁ true false) = center s₁ ∧ halfDirection (cell s₀ s₁ true false) = halfDirection s₀ ∧
    center (cell s₀ s₁ false true) = center s₀ ∧ halfDirection (cell s₀ s₁ false true) = halfDirection s₁ := by
  simp only [cell, Bool.false_eq_true, if_false, if_true]
  exact ⟨(exact_coordinates s₀ (center s₀) (halfDirection s₀)).1,
    (exact_coordinates s₁ (center s₁) (halfDirection s₁)).1,
    (exact_coordinates s₀ (center s₁) (halfDirection s₀)).2.1,
    (exact_coordinates s₀ (center s₁) (halfDirection s₀)).2.2,
    (exact_coordinates s₀ (center s₀) (halfDirection s₁)).2.1,
    (exact_coordinates s₀ (center s₀) (halfDirection s₁)).2.2⟩

abbrev Table := Bool → Bool → ℝ

def centerContribution (r : Table) : ℝ :=
  ((r true false - r false false) + (r true true - r false true)) / 2

def directionContribution (r : Table) : ℝ :=
  ((r false true - r false false) + (r true true - r true false)) / 2

def interaction (r : Table) : ℝ := r true true - r true false - r false true + r false false

/-- Two-path averaging exactly accounts for the difference between the native cells. -/
theorem contribution_sum (r : Table) :
    centerContribution r + directionContribution r = r true true - r false false := by
  unfold centerContribution directionContribution
  ring

/-- The same signed interaction changes either swap's conditional simple effect. -/
theorem interaction_is_difference_of_effects (r : Table) :
    interaction r = (r true true - r false true) - (r true false - r false false) ∧
    interaction r = (r true true - r true false) - (r false true - r false false) := by
  constructor <;> unfold interaction <;> ring

def cohortMean (xs : Finset Trial) (r : Trial → ℝ) : ℝ := (∑ t ∈ xs, r t) / (xs.card : ℝ)

def passValue (p : Prop) : ℝ := by
  classical
  exact if p then 1 else 0

def cohortTable (xs : Finset Trial) (r : Trial → Table) : Table :=
  fun c d => cohortMean xs (fun t => r t c d)

/-- Population two-path effects and interaction equal the means of matched per-unit effects. -/
theorem cohort_decomposition (xs : Finset Trial) (r : Trial → Table) :
    centerContribution (cohortTable xs r) = cohortMean xs (fun t => centerContribution (r t)) ∧
    directionContribution (cohortTable xs r) = cohortMean xs (fun t => directionContribution (r t)) ∧
    interaction (cohortTable xs r) = cohortMean xs (fun t => interaction (r t)) := by
  simp only [centerContribution, directionContribution, interaction, cohortTable, cohortMean,
    div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  constructor
  · ring
  constructor <;> ring

/-- A four-cell pass-rate table has absolute interaction at most two. -/
theorem interaction_unit_interval_bound (r : Table) (h : ∀ c d, r c d ∈ Set.Icc (0 : ℝ) 1) :
    |interaction r| ≤ 2 := by
  obtain ⟨a₀, a₁⟩ := h false false
  obtain ⟨b₀, b₁⟩ := h false true
  obtain ⟨c₀, c₁⟩ := h true false
  obtain ⟨d₀, d₁⟩ := h true true
  unfold interaction
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- Increasing a scalar threshold can remove at most one pass and cannot create one. -/
theorem threshold_drop (a b x : ℝ) (h : a ≤ b) :
    -1 ≤ passValue (b < x) - passValue (a < x) ∧ passValue (b < x) - passValue (a < x) ≤ 0 := by
  classical
  by_cases hb : b < x
  · have ha := lt_of_le_of_lt h hb
    simp [passValue, hb, ha]
  · by_cases ha : a < x <;> norm_num [passValue, hb, ha]

def thresholdTable (a₀ a₁ d₀ d₁ : ℝ) : Table :=
  fun c d => passValue ((if c then a₁ else a₀) < (if d then d₁ else d₀))

/-- A single comparison has stronger interaction bound and hence cannot make a checkerboard. -/
theorem one_comparison_interaction_bound (a₀ a₁ d₀ d₁ : ℝ) :
    |interaction (thresholdTable a₀ a₁ d₀ d₁)| ≤ 1 := by
  have hr := (interaction_is_difference_of_effects (thresholdTable a₀ a₁ d₀ d₁)).1
  rw [hr]
  simp only [thresholdTable, Bool.false_eq_true, if_false, if_true]
  rcases le_total a₀ a₁ with h | h
  · obtain ⟨lo₀, hi₀⟩ := threshold_drop a₀ a₁ d₀ h
    obtain ⟨lo₁, hi₁⟩ := threshold_drop a₀ a₁ d₁ h
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · obtain ⟨lo₀, hi₀⟩ := threshold_drop a₁ a₀ d₀ h
    obtain ⟨lo₁, hi₁⟩ := threshold_drop a₁ a₀ d₁ h
    exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- On an exactly singleton exclusive comparison, the abstract threshold table is the real diagnostic. -/
theorem singleton_score_interaction_bound (s₀ s₁ : Scores Key) (a b : Key) :
    |interaction (fun c d => passValue (Strict (fun x y => x = a ∧ y = b) (cell s₀ s₁ c d)))| ≤ 1 := by
  let r := thresholdTable (|contrast (center s₀) a b|) (|contrast (center s₁) a b|)
    (contrast (halfDirection s₀) a b) (contrast (halfDirection s₁) a b)
  have eq : (fun c d => passValue (Strict (fun x y => x = a ∧ y = b) (cell s₀ s₁ c d))) = r := by
    funext c d
    have p : Strict (fun x y => x = a ∧ y = b) (cell s₀ s₁ c d) ↔
        |contrast (center (if c then s₁ else s₀)) a b| < contrast (halfDirection (if d then s₁ else s₀)) a b := by
      rw [cell, strict_iff_all_thresholds]
      constructor
      · intro h
        exact h a b ⟨rfl, rfl⟩
      · rintro h x y ⟨rfl, rfl⟩
        exact h
    rw [propext p]
    cases c <;> cases d <;> rfl
  rw [eq]
  exact one_comparison_interaction_bound _ _ _ _

/-- Each trial's absolute interaction bound transfers to the mean without assuming independent trials. -/
theorem cohort_interaction_of_pointwise_caps (xs : Finset Trial) (r : Trial → Table) (cap : Trial → ℝ)
    (h : ∀ t ∈ xs, |interaction (r t)| ≤ cap t) :
    |interaction (cohortTable xs r)| ≤ cohortMean xs cap := by
  rw [(cohort_decomposition xs r).2.2]
  unfold cohortMean
  have hn : 0 ≤ (xs.card : ℝ) := Nat.cast_nonneg _
  have hn' : 0 ≤ (xs.card : ℝ)⁻¹ := inv_nonneg.mpr hn
  have hsum : |∑ t ∈ xs, interaction (r t)| ≤ ∑ t ∈ xs, cap t :=
    (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum h)
  simp only [div_eq_mul_inv, abs_mul, abs_of_nonneg hn']
  exact mul_le_mul_of_nonneg_right hsum hn'

/-- The mean cap tightens by one unit on each single-comparison trial. -/
theorem mixed_cohort_interaction_bound (xs : Finset Trial) (r : Trial → Table) (single : Trial → Prop)
    [DecidablePred single] (hs : ∀ t ∈ xs, single t → |interaction (r t)| ≤ 1)
    (hm : ∀ t ∈ xs, ¬ single t → |interaction (r t)| ≤ 2) :
    |interaction (cohortTable xs r)| ≤ (2 * (xs.card : ℝ) - ((xs.filter single).card : ℝ)) / (xs.card : ℝ) := by
  let cap (t : Trial) : ℝ := 2 - if single t then 1 else 0
  have hcap : ∀ t ∈ xs, |interaction (r t)| ≤ cap t := by
    intro t ht
    by_cases ht' : single t
    · simpa only [cap, if_pos ht', show (2 : ℝ) - 1 = 1 by norm_num] using hs t ht ht'
    · simpa [cap, ht'] using hm t ht ht'
  apply (cohort_interaction_of_pointwise_caps xs r cap hcap).trans
  have hsum : (∑ t ∈ xs, (if single t then (1 : ℝ) else 0)) = ((xs.filter single).card : ℝ) := by
    rw [← Finset.sum_filter]
    simp
  rw [cohortMean]
  change (∑ t ∈ xs, ((2 : ℝ) - (if single t then 1 else 0))) / (xs.card : ℝ) ≤ _
  rw [Finset.sum_sub_distrib, hsum]
  simp [nsmul_eq_mul, mul_comm]

inductive FixtureKey where
  | a | b | rival

def fixtureComparisons (left right : FixtureKey) : Prop := (left = .a ∨ left = .b) ∧ right = .rival

def fixtureCenter (choice : Bool) : FixtureKey → ℝ
  | .a => if choice then 2 else 0
  | .b => if choice then 0 else 2
  | .rival => 0

def fixtureDirection (choice : Bool) : FixtureKey → ℝ
  | .a => if choice then 3 else 1
  | .b => if choice then 1 else 3
  | .rival => 0

/-- Two exclusive comparisons sharing the rival key realize the diagonal checkerboard. -/
theorem two_comparison_fixture_checkerboard (c d : Bool) :
    Strict fixtureComparisons (hybrid (fixtureCenter c) (fixtureDirection d)) ↔ c = d := by
  rw [strict_iff_all_thresholds]
  cases c <;> cases d
  · refine ⟨fun _ => rfl, fun _ left right hab => ?_⟩
    cases left <;> cases right <;> simp [fixtureComparisons] at hab <;>
      norm_num [fixtureDirection, fixtureCenter, contrast]
  · constructor
    · intro h
      have bad := h .b .rival (by simp [fixtureComparisons])
      norm_num [fixtureDirection, fixtureCenter, contrast] at bad
    · intro h
      cases h
  · constructor
    · intro h
      have bad := h .a .rival (by simp [fixtureComparisons])
      norm_num [fixtureDirection, fixtureCenter, contrast] at bad
    · intro h
      cases h
  · refine ⟨fun _ => rfl, fun _ left right hab => ?_⟩
    cases left <;> cases right <;> simp [fixtureComparisons] at hab <;>
      norm_num [fixtureDirection, fixtureCenter, contrast]

/-- The three-key inventory attains both sharp endpoints by relabelling direction. -/
theorem two_comparison_sharp_endpoints :
    interaction (fun c d => passValue (Strict fixtureComparisons (hybrid (fixtureCenter c) (fixtureDirection d)))) = 2 ∧
    interaction (fun c d => passValue (Strict fixtureComparisons (hybrid (fixtureCenter c) (fixtureDirection (!d))))) = -2 := by
  classical
  simp only [interaction, two_comparison_fixture_checkerboard]
  norm_num [passValue]

end

end KAM.CenterDirectionFactorial
