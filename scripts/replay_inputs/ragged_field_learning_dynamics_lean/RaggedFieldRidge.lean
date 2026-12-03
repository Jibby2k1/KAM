import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.RaggedFieldRidge

variable {Site Example : Type*} [DecidableEq Site]

abbrev Cell (Site : Type*) := Site × Site

/-- The visible bank contains exactly one occurrence of each address and its matched target. -/
structure TrainingCase (Site : Type*) where
  query : Cell Site
  bank : Finset (Cell Site)
  target_mem : query ∈ bank

def score (M : Site → Site → ℝ) (q k : Cell Site) : ℝ :=
  M q.1 k.1 + M q.2 k.2

/-- A coordinate of the shared score matrix may be used in both fields. -/
noncomputable def multiplicity (q k : Cell Site) (i j : Site) : ℝ :=
  (if q.1 = i ∧ k.1 = j then 1 else 0) + (if q.2 = i ∧ k.2 = j then 1 else 0)

def Uses (q k : Cell Site) (i j : Site) : Prop :=
  (q.1 = i ∧ k.1 = j) ∨ (q.2 = i ∧ k.2 = j)

def ChangesIdentity (q k : Cell Site) (i : Site) : Prop :=
  (q.1 = i ∧ k.1 ≠ i) ∨ (q.2 = i ∧ k.2 ≠ i)

theorem multiplicity_nonneg (q k : Cell Site) (i j : Site) :
    0 ≤ multiplicity q k i j := by
  unfold multiplicity
  split_ifs <;> norm_num

/-- Aligned gold can only use a matching matrix coordinate. -/
theorem gold_cross_multiplicity_zero (q : Cell Site) {i j : Site} (distinct : i ≠ j) :
    multiplicity q q i j = 0 := by
  have impossible (a : Site) : ¬ (a = i ∧ a = j) :=
    fun h => distinct (h.1.symm.trans h.2)
  simp [multiplicity, impossible]

theorem positive_multiplicity_iff_use (q k : Cell Site) (i j : Site) :
    0 < multiplicity q k i j ↔ Uses q k i j := by
  unfold multiplicity Uses
  split_ifs <;> norm_num [*]

/-- Gold maximizes matching multiplicity in every coordinate, even for a repeated alias. -/
theorem diagonal_multiplicity_drop (q k : Cell Site) (i : Site) :
    0 ≤ multiplicity q q i i - multiplicity q k i i ∧
      (0 < multiplicity q q i i - multiplicity q k i i ↔ ChangesIdentity q k i) := by
  by_cases hq1 : q.1 = i <;> by_cases hq2 : q.2 = i <;>
    by_cases hk1 : k.1 = i <;> by_cases hk2 : k.2 = i <;>
      norm_num [multiplicity, ChangesIdentity, hq1, hq2, hk1, hk2]

noncomputable def normalizer (M : Site → Site → ℝ) (s : TrainingCase Site) : ℝ :=
  ∑ k ∈ s.bank, Real.exp (score M s.query k)

noncomputable def probability (M : Site → Site → ℝ) (s : TrainingCase Site)
    (k : Cell Site) : ℝ := Real.exp (score M s.query k) / normalizer M s

omit [DecidableEq Site] in
theorem normalizer_pos (M : Site → Site → ℝ) (s : TrainingCase Site) :
    0 < normalizer M s :=
  Finset.sum_pos (fun k _ => Real.exp_pos (score M s.query k)) ⟨s.query, s.target_mem⟩

omit [DecidableEq Site] in
theorem probability_pos (M : Site → Site → ℝ) (s : TrainingCase Site) (k : Cell Site) :
    0 < probability M s k :=
  div_pos (Real.exp_pos (score M s.query k)) (normalizer_pos M s)

omit [DecidableEq Site] in
theorem probability_sum_one (M : Site → Site → ℝ) (s : TrainingCase Site) :
    (∑ k ∈ s.bank, probability M s k) = 1 := by
  simp only [probability, div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ (ne_of_gt (normalizer_pos M s))

noncomputable def weightedMean (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (caseWeight : Example → ℝ)
    (observation : Example → Cell Site → ℝ) : ℝ :=
  ∑ t ∈ train, ∑ k ∈ (cases t).bank, caseWeight t * probability M (cases t) k * observation t k

omit [DecidableEq Site] in
private theorem weightedMean_nonneg {M : Site → Site → ℝ} {train : Finset Example}
    {cases : Example → TrainingCase Site} {caseWeight : Example → ℝ}
    {observation : Example → Cell Site → ℝ}
    (weights : ∀ t ∈ train, 0 < caseWeight t)
    (nonnegative : ∀ t ∈ train, ∀ k ∈ (cases t).bank, 0 ≤ observation t k) :
    0 ≤ weightedMean M train cases caseWeight observation :=
  Finset.sum_nonneg (fun t ht => Finset.sum_nonneg (fun k hk =>
    mul_nonneg (le_of_lt (mul_pos (weights t ht) (probability_pos M (cases t) k)))
      (nonnegative t ht k hk)))

omit [DecidableEq Site] in
private theorem weightedMean_pos_iff {M : Site → Site → ℝ} {train : Finset Example}
    {cases : Example → TrainingCase Site} {caseWeight : Example → ℝ}
    {observation : Example → Cell Site → ℝ}
    (weights : ∀ t ∈ train, 0 < caseWeight t)
    (nonnegative : ∀ t ∈ train, ∀ k ∈ (cases t).bank, 0 ≤ observation t k) :
    0 < weightedMean M train cases caseWeight observation ↔
      ∃ t ∈ train, ∃ k ∈ (cases t).bank, 0 < observation t k := by
  classical
  constructor
  · intro hp
    by_contra absent
    have hZero : weightedMean M train cases caseWeight observation = 0 := by
      unfold weightedMean
      apply Finset.sum_eq_zero
      intro t ht
      apply Finset.sum_eq_zero
      intro k hk
      have ho := le_antisymm (le_of_not_gt (fun h => absent ⟨t, ht, k, hk, h⟩))
        (nonnegative t ht k hk)
      simp [ho]
    exact (ne_of_gt hp) hZero
  · rintro ⟨t, ht, k, hk, hp⟩
    apply Finset.sum_pos'
    · intro u hu
      exact Finset.sum_nonneg (fun x hx => mul_nonneg
        (le_of_lt (mul_pos (weights u hu) (probability_pos M (cases u) x)))
          (nonnegative u hu x hx))
    · refine ⟨t, ht, ?_⟩
      apply Finset.sum_pos'
      · intro x hx
        exact mul_nonneg
          (le_of_lt (mul_pos (weights t ht) (probability_pos M (cases t) x)))
            (nonnegative t ht x hx)
      · exact ⟨k, hk, mul_pos (mul_pos (weights t ht) (probability_pos M (cases t) k)) hp⟩

def Activated (train : Finset Example) (cases : Example → TrainingCase Site) (i : Site) : Prop :=
  ∃ t ∈ train, ∃ k ∈ (cases t).bank, ChangesIdentity (cases t).query k i

def CrossObserved (train : Finset Example) (cases : Example → TrainingCase Site)
    (i j : Site) : Prop :=
  ∃ t ∈ train, ∃ k ∈ (cases t).bank, Uses (cases t).query k i j

/-- Coordinate equations for matched target list likelihood with positive ridge. -/
structure Stationary (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (caseWeight : Example → ℝ) (ridge : ℝ) : Prop where
  ridge_pos : 0 < ridge
  weights_pos : ∀ t ∈ train, 0 < caseWeight t
  coordinate : ∀ i j, ridge * M i j = weightedMean M train cases caseWeight
    (fun t k => multiplicity (cases t).query (cases t).query i j -
      multiplicity (cases t).query k i j)

noncomputable def perturb (M : Site → Site → ℝ) (i j : Site) (t : ℝ) (u v : Site) : ℝ :=
  M u v + if u = i ∧ v = j then t else 0

private theorem perturb_zero (M : Site → Site → ℝ) (i j : Site) : perturb M i j 0 = M := by
  funext u v
  by_cases hit : u = i ∧ v = j <;> simp [perturb, hit]

/-- The coefficient in a true matrix-coordinate perturbation is its use multiplicity. -/
theorem score_perturb (M : Site → Site → ℝ) (q k : Cell Site) (i j : Site) (t : ℝ) :
    score (perturb M i j t) q k = score M q k + t * multiplicity q k i j := by
  by_cases useA : q.1 = i ∧ k.1 = j <;> by_cases useB : q.2 = i ∧ k.2 = j <;>
    simp [score, perturb, multiplicity, useA, useB] <;> ring

noncomputable def loss (M : Site → Site → ℝ) (s : TrainingCase Site) : ℝ :=
  Real.log (normalizer M s) - score M s.query s.query

private theorem perturb_score_deriv (M : Site → Site → ℝ) (q k : Cell Site) (i j : Site) :
    HasDerivAt (fun t => score (perturb M i j t) q k) (multiplicity q k i j) 0 := by
  simp_rw [score_perturb]
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (multiplicity q k i j)).const_add (score M q k)

/-- The actual directional derivative of one ragged-bank likelihood, for one shared coordinate. -/
theorem loss_coordinate_derivative (M : Site → Site → ℝ) (s : TrainingCase Site) (i j : Site) :
    HasDerivAt (fun t => loss (perturb M i j t) s)
      (-(∑ k ∈ s.bank, probability M s k *
        (multiplicity s.query s.query i j - multiplicity s.query k i j))) 0 := by
  have hTerm (k : Cell Site) :
      HasDerivAt (fun t => Real.exp (score (perturb M i j t) s.query k))
        (Real.exp (score M s.query k) * multiplicity s.query k i j) 0 := by
    simpa only [perturb_zero] using (perturb_score_deriv M s.query k i j).exp
  have hPart : HasDerivAt (fun t => normalizer (perturb M i j t) s)
      (∑ k ∈ s.bank, Real.exp (score M s.query k) * multiplicity s.query k i j) 0 :=
    HasDerivAt.fun_sum (fun k _ => hTerm k)
  have hLog := (Real.hasDerivAt_log (x := normalizer (perturb M i j 0) s)
    (by simpa only [perturb_zero] using ne_of_gt (normalizer_pos M s))).comp 0 hPart
  have hLoss := hLog.sub (perturb_score_deriv M s.query s.query i j)
  convert hLoss using 1
  rw [perturb_zero]
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, probability_sum_one, one_mul]
  rw [Finset.mul_sum]
  have equal :
      (∑ k ∈ s.bank, probability M s k * multiplicity s.query k i j) =
        ∑ k ∈ s.bank, (normalizer M s)⁻¹ *
          (Real.exp (score M s.query k) * multiplicity s.query k i j) := by
    apply Finset.sum_congr rfl
    intro k _
    unfold probability
    ring
  rw [equal]
  ring

noncomputable def coordinateSlice (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (caseWeight : Example → ℝ)
    (ridge : ℝ) (i j : Site) (t : ℝ) : ℝ :=
  (∑ e ∈ train, caseWeight e * loss (perturb M i j t) (cases e)) +
    ridge / 2 * (M i j + t) ^ 2

/-- Aggregated exact directional derivative, including the positive coefficient's ridge term. -/
theorem training_coordinate_derivative (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (caseWeight : Example → ℝ)
    (ridge : ℝ) (i j : Site) :
    HasDerivAt (coordinateSlice M train cases caseWeight ridge i j)
      (ridge * M i j - weightedMean M train cases caseWeight
        (fun t k => multiplicity (cases t).query (cases t).query i j -
          multiplicity (cases t).query k i j)) 0 := by
  have hSingle (e : Example) :=
    (loss_coordinate_derivative M (cases e) i j).const_mul (caseWeight e)
  have hSum := HasDerivAt.fun_sum (u := train) (fun e _ => hSingle e)
  have hQuad : HasDerivAt (fun t : ℝ => ridge / 2 * (M i j + t) ^ 2) (ridge * M i j) 0 := by
    have hBase := (hasDerivAt_id (0 : ℝ)).const_add (M i j)
    convert (hBase.pow 2).const_mul (ridge / 2) using 1
    simp
    ring
  have hBoth := hSum.add hQuad
  convert hBoth using 1
  simp only [weightedMean, mul_neg, Finset.sum_neg_distrib, Finset.mul_sum, mul_assoc]
  ring

/-- Local minimality of the genuine coordinate slices yields the sign equations. -/
theorem stationary_of_coordinate_minima (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (caseWeight : Example → ℝ) (ridge : ℝ)
    (positive : 0 < ridge) (weights : ∀ t ∈ train, 0 < caseWeight t)
    (minima : ∀ i j, IsLocalMin (coordinateSlice M train cases caseWeight ridge i j) 0) :
    Stationary M train cases caseWeight ridge := by
  refine ⟨positive, weights, ?_⟩
  intro i j
  exact sub_eq_zero.mp ((minima i j).hasDerivAt_eq_zero
    (training_coordinate_derivative M train cases caseWeight ridge i j))

section FiniteMatrix

variable [Fintype Site]

noncomputable def objective (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (caseWeight : Example → ℝ) (ridge : ℝ) : ℝ :=
  (∑ e ∈ train, caseWeight e * loss M (cases e)) +
    ridge / 2 * ∑ p : Cell Site, (M p.1 p.2) ^ 2

/-- The coordinate slice is the whole finite objective up to the unrelated ridge coordinates. -/
theorem objective_perturb_split (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (caseWeight : Example → ℝ) (ridge : ℝ)
    (i j : Site) (t : ℝ) :
    objective (perturb M i j t) train cases caseWeight ridge =
      coordinateSlice M train cases caseWeight ridge i j t +
        ridge / 2 * ∑ p ∈ (Finset.univ : Finset (Cell Site)).erase (i, j), (M p.1 p.2) ^ 2 := by
  have hUnchanged :
      (∑ p ∈ (Finset.univ : Finset (Cell Site)).erase (i, j), (perturb M i j t p.1 p.2) ^ 2) =
        ∑ p ∈ (Finset.univ : Finset (Cell Site)).erase (i, j), (M p.1 p.2) ^ 2 := by
    apply Finset.sum_congr rfl
    intro p hp
    have different := (Finset.mem_erase.mp hp).1
    have hOff : ¬ (p.1 = i ∧ p.2 = j) := fun h => different (Prod.ext h.1 h.2)
    simp [perturb, hOff]
  have hDecomp := Finset.sum_erase_add (Finset.univ : Finset (Cell Site))
    (fun p => (perturb M i j t p.1 p.2) ^ 2) (Finset.mem_univ (i, j))
  unfold objective coordinateSlice
  rw [← hDecomp, hUnchanged]
  simp [perturb]
  ring

/-- Every finite global ridge minimizer satisfies the exact coordinate equations. -/
theorem stationary_of_global_minimum (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (caseWeight : Example → ℝ) (ridge : ℝ)
    (positive : 0 < ridge) (weights : ∀ e ∈ train, 0 < caseWeight e)
    (minimum : ∀ other : Site → Site → ℝ,
      objective M train cases caseWeight ridge ≤ objective other train cases caseWeight ridge) :
    Stationary M train cases caseWeight ridge := by
  apply stationary_of_coordinate_minima M train cases caseWeight ridge positive weights
  intro i j
  apply Filter.Eventually.of_forall
  intro t
  have h0 := objective_perturb_split M train cases caseWeight ridge i j 0
  rw [perturb_zero] at h0
  have hm := minimum (perturb M i j t)
  rw [h0, objective_perturb_split] at hm
  exact (add_le_add_iff_right _).mp hm

end FiniteMatrix

variable {M : Site → Site → ℝ} {train : Finset Example} {cases : Example → TrainingCase Site}
  {caseWeight : Example → ℝ} {ridge : ℝ}

/-- Diagonal sign is determined by genuine distractor discrimination, rather than occurrence. -/
theorem stationary_diagonal_sign (h : Stationary M train cases caseWeight ridge) (i : Site) :
    0 ≤ M i i ∧ (0 < M i i ↔ Activated train cases i) := by
  have obs (t : Example) (k : Cell Site) :=
    (diagonal_multiplicity_drop (cases t).query k i).1
  have hSign := weightedMean_nonneg (M := M) (cases := cases) h.weights_pos (fun t _ k _ => obs t k)
  rw [← h.coordinate i i] at hSign
  have hDiag : 0 ≤ M i i := by
    by_contra neg
    exact (not_lt_of_ge hSign) (mul_neg_of_pos_of_neg h.ridge_pos (lt_of_not_ge neg))
  refine ⟨hDiag, ?_⟩
  have hiff := weightedMean_pos_iff (M := M) (cases := cases) h.weights_pos (fun t _ k _ => obs t k)
  rw [← h.coordinate i i] at hiff
  rw [mul_pos_iff_of_pos_left h.ridge_pos] at hiff
  simpa only [Activated, (diagonal_multiplicity_drop _ _ _).2] using hiff

/-- Every cross entry is nonpositive and is strictly negative exactly on observed misuse. -/
theorem stationary_cross_sign (h : Stationary M train cases caseWeight ridge)
    {i j : Site} (different : i ≠ j) :
    M i j ≤ 0 ∧ (M i j < 0 ↔ CrossObserved train cases i j) := by
  let obs := fun (t : Example) (k : Cell Site) => multiplicity (cases t).query k i j
  have hEq : ridge * M i j = -(weightedMean M train cases caseWeight obs) := by
    rw [h.coordinate]
    simp only [gold_cross_multiplicity_zero _ different, zero_sub, weightedMean,
      mul_neg, Finset.sum_neg_distrib, obs]
  have hSign := weightedMean_nonneg (M := M) (cases := cases) (observation := obs) h.weights_pos
    (fun t _ k _ => multiplicity_nonneg (cases t).query k i j)
  refine ⟨?_, ?_⟩
  · by_contra positive
    have hmul := mul_pos h.ridge_pos (lt_of_not_ge positive)
    rw [hEq] at hmul
    linarith
  · have hWeight := weightedMean_pos_iff (M := M) (cases := cases) (observation := obs) h.weights_pos
      (fun t _ k _ => multiplicity_nonneg (cases t).query k i j)
    have hSignFlip : M i j < 0 ↔ 0 < weightedMean M train cases caseWeight obs := by
      constructor
      · intro hn
        have hm := mul_neg_of_pos_of_neg h.ridge_pos hn
        rw [hEq] at hm
        linarith
      · intro hp
        by_contra hn
        have hm := mul_nonneg (le_of_lt h.ridge_pos) (le_of_not_gt hn)
        rw [hEq] at hm
        linarith
    rw [hSignFlip, hWeight]
    simp only [CrossObserved, obs, positive_multiplicity_iff_use]

omit [DecidableEq Site] in
private theorem observed_cross_implies_active {i j : Site} (different : i ≠ j)
    (observed : CrossObserved train cases i j) : Activated train cases i := by
  obtain ⟨t, ht, k, hk, use⟩ := observed
  refine ⟨t, ht, k, hk, ?_⟩
  rcases use with ⟨hq, hk⟩ | ⟨hq, hk⟩
  · exact Or.inl ⟨hq, fun h => different (h.symm.trans hk)⟩
  · exact Or.inr ⟨hq, fun h => different (h.symm.trans hk)⟩

/-- With no activating discrimination, the entire query row is exactly zero. -/
theorem stationary_unactivated_row_zero (h : Stationary M train cases caseWeight ridge)
    {i : Site} (inactive : ¬ Activated train cases i) (j : Site) : M i j = 0 := by
  by_cases equal : i = j
  · subst j
    exact le_antisymm (le_of_not_gt (fun hp => inactive ((stationary_diagonal_sign h i).2.mp hp)))
      (stationary_diagonal_sign h i).1
  · obtain ⟨weak, strict⟩ := stationary_cross_sign h equal
    have notNeg : ¬ M i j < 0 := fun hn => inactive (observed_cross_implies_active equal (strict.mp hn))
    exact le_antisymm weak (le_of_not_gt notNeg)

/-- Each field has a nonnegative gold gap, with strictness exactly on activated mismatches. -/
theorem stationary_field_comparison (h : Stationary M train cases caseWeight ridge) (i j : Site) :
    M i j ≤ M i i ∧ (M i j < M i i ↔ Activated train cases i ∧ j ≠ i) := by
  by_cases equal : i = j
  · subst j
    simp
  · obtain ⟨hCross, _⟩ := stationary_cross_sign h equal
    obtain ⟨hDiag, diagPos⟩ := stationary_diagonal_sign h i
    have weak := hCross.trans hDiag
    refine ⟨weak, ?_⟩
    constructor
    · intro hs
      refine ⟨?_, Ne.symm equal⟩
      by_contra inactive
      rw [stationary_unactivated_row_zero h inactive j,
        stationary_unactivated_row_zero h inactive i] at hs
      exact (lt_irrefl 0) hs
    · exact fun active => hCross.trans_lt (diagPos.mpr active.1)

/-- Two-field strict transfer is exactly separation on at least one activated field. -/
theorem stationary_pair_comparison (h : Stationary M train cases caseWeight ridge)
    (q k : Cell Site) :
    score M q k ≤ score M q q ∧
      (score M q k < score M q q ↔
        (Activated train cases q.1 ∧ k.1 ≠ q.1) ∨
          (Activated train cases q.2 ∧ k.2 ≠ q.2)) := by
  obtain ⟨weakA, strictA⟩ := stationary_field_comparison h q.1 k.1
  obtain ⟨weakB, strictB⟩ := stationary_field_comparison h q.2 k.2
  refine ⟨add_le_add weakA weakB, ?_⟩
  constructor
  · intro total
    by_cases a : M q.1 k.1 < M q.1 q.1
    · exact Or.inl (strictA.mp a)
    · by_cases b : M q.2 k.2 < M q.2 q.2
      · exact Or.inr (strictB.mp b)
      · have ea := le_antisymm weakA (le_of_not_gt a)
        have eb := le_antisymm weakB (le_of_not_gt b)
        unfold score at total
        rw [ea, eb] at total
        exact False.elim ((lt_irrefl _) total)
  · rintro (a | b)
    · exact add_lt_add_of_lt_of_le (strictA.mpr a) weakB
    · exact add_lt_add_of_le_of_lt weakA (strictB.mpr b)

/-- When both requested aliases are active, every available non-target address loses strictly. -/
theorem both_active_strict_on_any_bank (h : Stationary M train cases caseWeight ridge)
    (q k : Cell Site) (activeFirst : Activated train cases q.1)
    (activeSecond : Activated train cases q.2) (wrong : k ≠ q) :
    score M q k < score M q q := by
  apply (stationary_pair_comparison h q k).2.mpr
  by_cases first : k.1 = q.1
  · exact Or.inr ⟨activeSecond, fun second => wrong (Prod.ext first second)⟩
  · exact Or.inl ⟨activeFirst, first⟩

/-- A held bank succeeds exactly when each rival differs on an activated field. -/
theorem strict_bank_iff_activation_separates (h : Stationary M train cases caseWeight ridge)
    (q : Cell Site) (bank : Finset (Cell Site)) :
    (∀ k ∈ bank, k ≠ q → score M q k < score M q q) ↔
      ∀ k ∈ bank, k ≠ q → (Activated train cases q.1 ∧ k.1 ≠ q.1) ∨
          (Activated train cases q.2 ∧ k.2 ≠ q.2) := by
  constructor
  · intro hs k hk hd
    exact (stationary_pair_comparison h q k).2.mp (hs k hk hd)
  · intro hs k hk hd
    exact (stationary_pair_comparison h q k).2.mpr (hs k hk hd)

/-- Ties are exact agreement on all activated fields, with inactive fields free. -/
theorem stationary_tie_iff (h : Stationary M train cases caseWeight ridge) (q k : Cell Site) :
    score M q k = score M q q ↔
      (Activated train cases q.1 → k.1 = q.1) ∧
        (Activated train cases q.2 → k.2 = q.2) := by
  obtain ⟨weak, strict⟩ := stationary_pair_comparison h q k
  constructor
  · intro tie
    refine ⟨fun a => ?_, fun b => ?_⟩
    · by_contra differs
      have hf := strict.mpr (Or.inl ⟨a, differs⟩)
      rw [tie] at hf
      exact (lt_irrefl _) hf
    · by_contra differs
      have hf := strict.mpr (Or.inr ⟨b, differs⟩)
      rw [tie] at hf
      exact (lt_irrefl _) hf
  · rintro ⟨alignFirst, alignSecond⟩
    apply le_antisymm weak
    apply le_of_not_gt
    intro hlt
    rcases strict.mp hlt with ⟨seen, differs⟩ | ⟨seen, differs⟩
    · exact differs (alignFirst seen)
    · exact differs (alignSecond seen)

/-- The same exact criterion applies to physical slots, even if two slots carry the same address. -/
theorem strict_physical_bank_iff_activation_separates {Slot : Type*}
    (h : Stationary M train cases caseWeight ridge)
    (carrier : Slot → Cell Site) (gold : Slot) (bank : Finset Slot) :
    (∀ k ∈ bank, k ≠ gold → score M (carrier gold) (carrier k) <
      score M (carrier gold) (carrier gold)) ↔
    ∀ k ∈ bank, k ≠ gold →
      (Activated train cases (carrier gold).1 ∧ (carrier k).1 ≠ (carrier gold).1) ∨
        (Activated train cases (carrier gold).2 ∧ (carrier k).2 ≠ (carrier gold).2) := by
  constructor
  · intro hs k hk hd
    exact (stationary_pair_comparison h (carrier gold) (carrier k)).2.mp (hs k hk hd)
  · intro hs k hk hd
    exact (stationary_pair_comparison h (carrier gold) (carrier k)).2.mpr (hs k hk hd)

def quietCase : TrainingCase (Fin 2) :=
  ⟨(0, 1), {(0, 1), (0, 0)}, by decide⟩

def addedCase : TrainingCase (Fin 2) :=
  ⟨(0, 1), {(0, 1), (1, 1)}, by decide⟩

def toyCases (e : Fin 2) : TrainingCase (Fin 2) := if e = 0 then quietCase else addedCase

def quietTraining : Finset (Fin 2) := {0}

def expandedTraining : Finset (Fin 2) := {0, 1}

def raggedHeld : Finset (Cell (Fin 2)) := {(0, 1), (0, 0), (1, 1)}

/-- Both aliases occur at fit, but the first one activates only when the extra bank is added. -/
theorem toy_occurrence_is_not_activation :
    (toyCases 0).query = (0, 1) ∧
    ¬ Activated quietTraining toyCases 0 ∧
    Activated quietTraining toyCases 1 ∧
    Activated expandedTraining toyCases 0 ∧
    Activated expandedTraining toyCases 1 := by
  refine ⟨by decide, ?_, ?_, ?_, ?_⟩
  · rintro ⟨t, ht, k, hk, changes⟩
    have hT : t = 0 := by simpa [quietTraining] using ht
    subst t
    have hK : k = (0, 1) ∨ k = (0, 0) := by simpa [toyCases, quietCase] using hk
    rcases hK with rfl | rfl <;>
      simp [ChangesIdentity, toyCases, quietCase] at changes
  · exact ⟨0, by decide, (0, 0), by decide, Or.inr ⟨rfl, by decide⟩⟩
  · exact ⟨1, by decide, (1, 1), by decide, Or.inl ⟨rfl, by decide⟩⟩
  · exact ⟨0, by decide, (0, 0), by decide, Or.inr ⟨rfl, by decide⟩⟩

/-- On the ragged bank, quiet fitting ties one rival, and the one additional activating
example gives strict complete retrieval. A different one-field rival already loses. -/
theorem toy_ragged_tie_rescue_and_transfer {quiet expanded : Fin 2 → Fin 2 → ℝ}
    {weights : Fin 2 → ℝ} {strength : ℝ}
    (before : Stationary quiet quietTraining toyCases weights strength)
    (after : Stationary expanded expandedTraining toyCases weights strength) :
    (1, 0) ∉ raggedHeld ∧ (0, 1) ∈ raggedHeld ∧
    score quiet (0, 1) (1, 1) = score quiet (0, 1) (0, 1) ∧
    score quiet (0, 1) (0, 0) < score quiet (0, 1) (0, 1) ∧
      ∀ k ∈ raggedHeld, k ≠ (0, 1) → score expanded (0, 1) k < score expanded (0, 1) (0, 1) := by
  obtain ⟨_, noFirst, hasSecond, firstAfter, secondAfter⟩ := toy_occurrence_is_not_activation
  refine ⟨by decide, by decide, ?_, ?_, ?_⟩
  · exact (stationary_tie_iff before (0, 1) (1, 1)).mpr ⟨fun a => (noFirst a).elim, fun _ => rfl⟩
  · exact (stationary_pair_comparison before (0, 1) (0, 0)).2.mpr
      (Or.inr ⟨hasSecond, by decide⟩)
  · exact fun k _ wrong => both_active_strict_on_any_bank after (0, 1) k firstAfter secondAfter wrong

end KAM.RaggedFieldRidge
