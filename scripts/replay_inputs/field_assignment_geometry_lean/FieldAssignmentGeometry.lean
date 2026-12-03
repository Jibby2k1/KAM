import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.FieldAssignmentGeometry

variable {Row Col Site : Type*} [DecidableEq Site]

/-- Additive field scores give an exact product partition on a full Cartesian bank. -/
theorem cartesian_partition (rows : Finset Row) (cols : Finset Col)
    (u : Row → ℝ) (v : Col → ℝ) :
    (∑ r ∈ rows, ∑ c ∈ cols, Real.exp (u r + v c)) =
      (∑ r ∈ rows, Real.exp (u r)) * (∑ c ∈ cols, Real.exp (v c)) := by
  rw [Finset.sum_mul_sum]
  simp only [Real.exp_add]

/-- The finite full-bank cross entropy is exactly the sum of two field cross entropies. -/
theorem cartesian_nll (rows : Finset Row) (cols : Finset Col) (u : Row → ℝ) (v : Col → ℝ)
    {r0 : Row} {c0 : Col} (hr : r0 ∈ rows) (hc : c0 ∈ cols) :
    Real.log (∑ r ∈ rows, ∑ c ∈ cols, Real.exp (u r + v c)) - (u r0 + v c0) =
      (Real.log (∑ r ∈ rows, Real.exp (u r)) - u r0) +
      (Real.log (∑ c ∈ cols, Real.exp (v c)) - v c0) := by
  have hu : 0 < ∑ r ∈ rows, Real.exp (u r) :=
    Finset.sum_pos (fun r _ => Real.exp_pos (u r)) ⟨r0, hr⟩
  have hv : 0 < ∑ c ∈ cols, Real.exp (v c) :=
    Finset.sum_pos (fun c _ => Real.exp_pos (v c)) ⟨c0, hc⟩
  rw [cartesian_partition, Real.log_mul (ne_of_gt hu) (ne_of_gt hv)]
  ring

noncomputable def binaryLoss (margin : ℝ) := Real.log (1 + Real.exp (-margin))

noncomputable def response (margin : ℝ) := Real.exp (-margin) / (1 + Real.exp (-margin))

/-- Binary field cross entropy written as a function of the winning margin. -/
theorem binary_nll (win lose : ℝ) :
    Real.log (Real.exp win + Real.exp lose) - win = binaryLoss (win - lose) := by
  have rewrite_sum :
      Real.exp win + Real.exp lose = Real.exp win * (1 + Real.exp (-(win - lose))) := by
    rw [mul_add, mul_one, ← Real.exp_add]
    congr 2
    ring
  have hpos : 0 < 1 + Real.exp (-(win - lose)) := by positivity
  rw [rewrite_sum, Real.log_mul (ne_of_gt (Real.exp_pos _)) (ne_of_gt hpos), Real.log_exp]
  unfold binaryLoss
  ring

/-- The scalar derivative used in the ridge coordinate equations. -/
theorem binary_nll_derivative (m : ℝ) :
    HasDerivAt binaryLoss (-response m) m := by
  have hInner : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (-(Real.exp (-m))) m := by
    convert (((hasDerivAt_id m).neg.exp).const_add 1) using 1
    simp
  have hPos : 0 < 1 + Real.exp (-m) := by positivity
  convert (Real.hasDerivAt_log (ne_of_gt hPos)).comp m hInner using 1
  unfold response
  ring

/-- Concrete four-cell pair loss, with a separate observed margin for each field. -/
theorem two_by_two_nll (M : Site → Site → ℝ) {a b : Site} (different : a ≠ b) :
    Real.log (∑ r ∈ ({a, b} : Finset Site), ∑ c ∈ ({a, b} : Finset Site),
      Real.exp (M a r + M b c)) - (M a a + M b b) =
      binaryLoss (M a a - M a b) + binaryLoss (M b b - M b a) := by
  have ha : a ∈ ({a, b} : Finset Site) := by simp
  have hb : b ∈ ({a, b} : Finset Site) := by simp
  rw [cartesian_nll _ _ (M a) (M b) ha hb]
  simp only [Finset.sum_insert (by simpa using different : a ∉ ({b} : Finset Site)),
    Finset.sum_singleton]
  rw [binary_nll, add_comm (Real.exp (M b a)) (Real.exp (M b b)), binary_nll]

/-- First-order equations for the unweighted fit graph, with the loss denominator
absorbed into the positive effective ridge coefficient. -/
structure Stationary (M : Site → Site → ℝ) (neighbors : Site → Finset Site) (ridge : ℝ) : Prop where
  ridge_pos : 0 < ridge
  diagonal : ∀ i, ridge * M i i = ∑ j ∈ neighbors i, response (M i i - M i j)
  off_diagonal : ∀ i j, i ≠ j →
    ridge * M i j = if j ∈ neighbors i then -(response (M i i - M i j)) else 0

noncomputable def diagonalSlice (M : Site → Site → ℝ) (neighbors : Site → Finset Site)
    (ridge : ℝ) (i : Site) (t : ℝ) : ℝ :=
  (∑ j ∈ neighbors i, binaryLoss (t - M i j)) + ridge / 2 * t ^ 2

noncomputable def crossSlice (M : Site → Site → ℝ) (neighbors : Site → Finset Site)
    (ridge : ℝ) (i j : Site) (t : ℝ) : ℝ :=
  (if j ∈ neighbors i then binaryLoss (M i i - t) else 0) + ridge / 2 * t ^ 2

private theorem ridge_quad_derivative (ridge t : ℝ) :
    HasDerivAt (fun v : ℝ => ridge / 2 * v ^ 2) (ridge * t) t := by
  convert (hasDerivAt_pow 2 t).const_mul (ridge / 2) using 1
  norm_num
  ring

omit [DecidableEq Site] in
/-- Exact diagonal coordinate derivative of the reduced ridge objective. -/
theorem diagonal_slice_derivative (M : Site → Site → ℝ) (neighbors : Site → Finset Site)
    (ridge : ℝ) (i : Site) (t : ℝ) :
    HasDerivAt (diagonalSlice M neighbors ridge i)
      (ridge * t - ∑ j ∈ neighbors i, response (t - M i j)) t := by
  have hp : ∀ j ∈ neighbors i, HasDerivAt (fun v : ℝ => binaryLoss (v - M i j))
      (-(response (t - M i j))) t := by
    intro j _
    convert (binary_nll_derivative (t - M i j)).comp t ((hasDerivAt_id t).sub_const (M i j))
      using 1
    simp
  have hs := (HasDerivAt.fun_sum hp).add (ridge_quad_derivative ridge t)
  rw [Finset.sum_neg_distrib] at hs
  convert hs using 1
  ring

/-- Exact off-diagonal coordinate derivative of the reduced ridge objective. -/
theorem cross_slice_derivative (M : Site → Site → ℝ) (neighbors : Site → Finset Site)
    (ridge : ℝ) (i j : Site) (t : ℝ) :
    HasDerivAt (crossSlice M neighbors ridge i j)
      (ridge * t + if j ∈ neighbors i then response (M i i - t) else 0) t := by
  have hr := ridge_quad_derivative ridge t
  change HasDerivAt
    (fun v : ℝ => (if j ∈ neighbors i then binaryLoss (M i i - v) else 0) + ridge / 2 * v ^ 2)
    (ridge * t + if j ∈ neighbors i then response (M i i - t) else 0) t
  split_ifs with observed
  · have hp : HasDerivAt (fun v : ℝ => binaryLoss (M i i - v)) (response (M i i - t)) t := by
      convert (binary_nll_derivative (M i i - t)).comp t ((hasDerivAt_id t).const_sub (M i i))
        using 1
      simp
    simpa only [add_comm (ridge * t)] using hp.add hr
  · simpa only [zero_add, add_zero] using hr

/-- Coordinatewise local minimality of the explicit finite ridge slices implies the stationarity equations.
For a graph without self loops these are the corresponding slices up to constant terms. -/
theorem stationary_of_coordinate_minima (M : Site → Site → ℝ) (neighbors : Site → Finset Site)
    (ridge : ℝ) (ridgePos : 0 < ridge)
    (diagMin : ∀ i, IsLocalMin (diagonalSlice M neighbors ridge i) (M i i))
    (offMin : ∀ i j, i ≠ j → IsLocalMin (crossSlice M neighbors ridge i j) (M i j)) :
    Stationary M neighbors ridge := by
  refine ⟨ridgePos, ?_, ?_⟩
  · intro i
    have h := (diagMin i).hasDerivAt_eq_zero (diagonal_slice_derivative M neighbors ridge i (M i i))
    linarith
  · intro i j different
    have h := (offMin i j different).hasDerivAt_eq_zero
      (cross_slice_derivative M neighbors ridge i j (M i j))
    split_ifs at h ⊢ <;> linarith

private theorem response_pos (x : ℝ) : 0 < response x := by
  unfold response
  positivity

/-- Every seen query alias gets a positive diagonal weight. -/
theorem stationary_exposed_diagonal_pos {M : Site → Site → ℝ} {neighbors : Site → Finset Site}
    {ridge : ℝ} (h : Stationary M neighbors ridge) {i : Site} (seen : (neighbors i).Nonempty) :
    0 < M i i := by
  have hp : 0 < ridge * M i i := by
    rw [h.diagonal]
    exact Finset.sum_pos (fun j _ => response_pos (M i i - M i j)) seen
  exact pos_of_mul_pos_right hp (le_of_lt h.ridge_pos)

/-- A cross weight is strictly negative on an observed edge and exactly zero off the fit graph. -/
theorem stationary_off_diagonal {M : Site → Site → ℝ} {neighbors : Site → Finset Site} {ridge : ℝ}
    (h : Stationary M neighbors ridge) {i j : Site} (distinct : i ≠ j) :
    if j ∈ neighbors i then M i j < 0 else M i j = 0 := by
  have he := h.off_diagonal i j distinct
  split_ifs at he ⊢ with hSeen
  · have hn : ridge * M i j < 0 := by
      rw [he]
      exact neg_lt_zero.mpr (response_pos _)
    exact neg_of_mul_neg_right hn (le_of_lt h.ridge_pos)
  · exact (mul_eq_zero.mp he).resolve_left (ne_of_gt h.ridge_pos)

/-- A query alias absent from the entire fitted graph has an exactly zero row. -/
theorem stationary_unexposed_row_zero {M : Site → Site → ℝ} {neighbors : Site → Finset Site}
    {ridge : ℝ} (h : Stationary M neighbors ridge) {i : Site} (unseen : neighbors i = ∅)
    (j : Site) : M i j = 0 := by
  by_cases equal : i = j
  · subst j
    have he := h.diagonal i
    rw [unseen, Finset.sum_empty] at he
    exact (mul_eq_zero.mp he).resolve_left (ne_of_gt h.ridge_pos)
  · simpa [unseen] using stationary_off_diagonal h equal

def orderedScore (M : Site → Site → ℝ) (a b r c : Site) := M a r + M b c

private theorem field_gap_positive {M : Site → Site → ℝ} {neighbors : Site → Finset Site}
    {ridge : ℝ} (h : Stationary M neighbors ridge) {i j : Site} (seen : (neighbors i).Nonempty)
    (different : i ≠ j) : M i j < M i i := by
  have hd := stationary_exposed_diagonal_pos h seen
  have hoff := stationary_off_diagonal h different
  split_ifs at hoff
  · linarith
  · linarith

private theorem field_gap_nonnegative {M : Site → Site → ℝ} {neighbors : Site → Finset Site}
    {ridge : ℝ} (h : Stationary M neighbors ridge) {i j : Site} (seen : (neighbors i).Nonempty) :
    M i j ≤ M i i := by
  by_cases equal : i = j
  · subst j
    exact le_rfl
  · exact le_of_lt (field_gap_positive h seen equal)

/-- Any non-target candidate loses strictly when both query identities were individually seen.
The scoring bank can be sparse, provided the target is present for retrieval. -/
theorem stationary_strict_transfer {M : Site → Site → ℝ} {neighbors : Site → Finset Site}
    {ridge : ℝ} (h : Stationary M neighbors ridge) {a b r c : Site}
    (seenA : (neighbors a).Nonempty) (seenB : (neighbors b).Nonempty)
    (wrong : a ≠ r ∨ b ≠ c) : orderedScore M a b r c < orderedScore M a b a b := by
  rcases wrong with hr | hc
  · exact add_lt_add_of_lt_of_le (field_gap_positive h seenA hr) (field_gap_nonnegative h seenB)
  · exact add_lt_add_of_le_of_lt (field_gap_nonnegative h seenA) (field_gap_positive h seenB hc)

/-- A reciprocal two-cell test can succeed while full-bank ranking ties on an unexposed field. -/
theorem missing_alias_reciprocal_and_tie {M : Site → Site → ℝ} {neighbors : Site → Finset Site}
    {ridge : ℝ} (h : Stationary M neighbors ridge) {a b : Site} (different : a ≠ b)
    (seen : (neighbors a).Nonempty) (unseen : neighbors b = ∅) :
    orderedScore M a b b a < orderedScore M a b a b ∧
      orderedScore M b a a b < orderedScore M b a b a ∧
      orderedScore M a b a a = orderedScore M a b a b ∧
      orderedScore M b a a a = orderedScore M b a b a := by
  have hbA := stationary_unexposed_row_zero h unseen a
  have hbB := stationary_unexposed_row_zero h unseen b
  have ha := field_gap_positive h seen different
  simp [orderedScore, hbA, hbB, ha]

def exchangeOverride (M : Site → Site → ℝ) (a b : Site) (value : ℝ) (i j : Site) : ℝ :=
  if (i = a ∧ j = b) ∨ (i = b ∧ j = a) then value else M i j

private theorem unchanged_field {M : Site → Site → ℝ} {a b x y j : Site} {value : ℝ}
    (ab : a ≠ b) (notXY : ¬ (x = a ∧ y = b)) (notYX : ¬ (x = b ∧ y = a))
    (inBank : j = x ∨ j = y) : exchangeOverride M a b value x j = M x j := by
  rcases inBank with hj | hj <;> subst j
  · have here : ¬ ((x = a ∧ x = b) ∨ (x = b ∧ x = a)) := by
      rintro (⟨ha, hb⟩ | ⟨hb, ha⟩) <;> exact ab (ha.symm.trans hb)
    simp [exchangeOverride, here]
  · simp [exchangeOverride, notXY, notYX]

/-- Changing only the two cross entries of an unobserved edge leaves every score unchanged
on any other full two-symbol fit table. -/
theorem unobserved_exchange_preserves_fit_logits {M : Site → Site → ℝ} {a b x y r c : Site}
    {value : ℝ} (ab : a ≠ b) (notXY : ¬ (x = a ∧ y = b)) (notYX : ¬ (x = b ∧ y = a))
    (hr : r = x ∨ r = y) (hc : c = x ∨ c = y) :
    orderedScore (exchangeOverride M a b value) x y r c = orderedScore M x y r c := by
  rw [orderedScore, orderedScore, unchanged_field ab notXY notYX hr,
    unchanged_field ab (fun h => notYX ⟨h.2, h.1⟩) (fun h => notXY ⟨h.2, h.1⟩)
      (hc.symm : c = y ∨ c = x)]

/-- Raising the unseen cross entries makes the transposed candidate the unique winner in
the complete two-symbol bank, including both one-field distractors. -/
theorem exchange_transpose_strict_top {M : Site → Site → ℝ} {a b r c : Site} {value : ℝ}
    (ab : a ≠ b) (aboveA : M a a < value) (aboveB : M b b < value)
    (hr : r = a ∨ r = b) (hc : c = a ∨ c = b) (wrong : r ≠ b ∨ c ≠ a) :
    let changed := exchangeOverride M a b value
    orderedScore changed a b r c < orderedScore changed a b b a := by
  dsimp only
  rcases hr with hr | hr <;> rcases hc with hc | hc <;> subst r <;> subst c
  · simp [orderedScore, exchangeOverride, ab, Ne.symm ab]
    linarith
  · simp [orderedScore, exchangeOverride, ab, Ne.symm ab]
    linarith
  · simp at wrong
  · simp [orderedScore, exchangeOverride, ab, Ne.symm ab, aboveB]

/-- The same two cross entries can force both held queries to prefer the transpose. -/
theorem exchange_strictly_reverses_held_pair {M : Site → Site → ℝ} {a b : Site} {value : ℝ}
    (ab : a ≠ b) (aboveA : M a a < value) (aboveB : M b b < value) :
    let changed := exchangeOverride M a b value
    orderedScore changed a b a b < orderedScore changed a b b a ∧
      orderedScore changed b a b a < orderedScore changed b a a b := by
  dsimp only
  simp [orderedScore, exchangeOverride, ab, Ne.symm ab]
  constructor <;> linarith

omit [DecidableEq Site] in
/-- Equal exposure under a role-symmetric score cannot distinguish transposed cells. -/
theorem symmetrized_score_ties_transpose (M : Site → Site → ℝ) (a b r c : Site) :
    (orderedScore M a b r c + orderedScore M a b c r) / 2 =
      (orderedScore M a b c r + orderedScore M a b r c) / 2 := by ring

def fourCycle (i : Fin 4) : Finset (Fin 4) :=
  if i = 0 ∨ i = 2 then {1, 3} else {0, 2}

noncomputable def cycleScores (i j : Fin 4) : ℝ :=
  if i = j then 2 * Real.log 2 / 3
  else if j ∈ fourCycle i then -(Real.log 2 / 3) else 0

private theorem response_log_two : response (Real.log 2) = 1 / 3 := by
  unfold response
  rw [Real.exp_neg, Real.exp_log (by norm_num : 0 < (2 : ℝ))]
  norm_num

private theorem cycle_neighbor_mass {i j : Fin 4} (same : i ≠ j) (near : j ∈ fourCycle i) :
    response (cycleScores i i - cycleScores i j) = 1 / 3 := by
  rw [show cycleScores i i - cycleScores i j = Real.log 2 by
    simp [cycleScores, same, near]
    ring]
  exact response_log_two

/-- A four-cycle has a genuine finite stationary solution at an exact real logarithmic scale. -/
theorem connected_cycle_stationary_witness :
    Stationary cycleScores fourCycle (1 / Real.log 2) := by
  have hLog : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hNZ := ne_of_gt hLog
  refine ⟨div_pos one_pos hLog, ?_, ?_⟩
  · intro i
    calc
      (1 / Real.log 2) * cycleScores i i = 2 / 3 := by
        simp [cycleScores]
        field_simp
      _ = ∑ j ∈ fourCycle i, (1 / 3 : ℝ) := by
        have count : (fourCycle i).card = 2 := by fin_cases i <;> decide
        rw [Finset.sum_const, count]
        norm_num
      _ = _ := by
        apply Finset.sum_congr rfl
        intro j hj
        have noSelf : i ∉ fourCycle i := by fin_cases i <;> decide
        have different : i ≠ j := fun equal => noSelf (equal ▸ hj)
        exact (cycle_neighbor_mass different hj).symm
  · intro i j different
    split_ifs with near
    · rw [cycle_neighbor_mass different near]
      simp only [cycleScores, if_neg different, if_pos near]
      field_simp
    · simp [cycleScores, different, near]

/-- In the same connected four-cycle, both held transpose directions reverse at a fit-null override. -/
theorem connected_cycle_transfer_and_nonidentification :
    let changed := exchangeOverride cycleScores 0 2 2
    orderedScore cycleScores 0 2 2 0 < orderedScore cycleScores 0 2 0 2 ∧
    orderedScore cycleScores 2 0 0 2 < orderedScore cycleScores 2 0 2 0 ∧
    (∀ x y r c : Fin 4, y ∈ fourCycle x → (r = x ∨ r = y) → (c = x ∨ c = y) →
      orderedScore changed x y r c = orderedScore cycleScores x y r c) ∧
    orderedScore changed 0 2 0 2 < orderedScore changed 0 2 2 0 ∧
    orderedScore changed 2 0 2 0 < orderedScore changed 2 0 0 2 := by
  dsimp only
  have seen0 : (fourCycle 0).Nonempty := ⟨1, by decide⟩
  have seen2 : (fourCycle 2).Nonempty := ⟨1, by decide⟩
  refine ⟨stationary_strict_transfer connected_cycle_stationary_witness seen0 seen2
    (Or.inl (by decide)), stationary_strict_transfer connected_cycle_stationary_witness seen2 seen0
      (Or.inl (by decide)), ?_, ?_⟩
  · intro x y r c near hr hc
    apply unobserved_exchange_preserves_fit_logits (by decide) _ _ hr hc
    · rintro ⟨rfl, rfl⟩
      exact (by decide : (2 : Fin 4) ∉ fourCycle 0) near
    · rintro ⟨rfl, rfl⟩
      exact (by decide : (0 : Fin 4) ∉ fourCycle 2) near
  · have logBound : Real.log 2 ≤ 1 := by
      have bound := Real.log_le_sub_one_of_pos (by norm_num : 0 < (2 : ℝ))
      norm_num at bound
      exact bound
    apply exchange_strictly_reverses_held_pair (by decide) <;> simp [cycleScores] <;> linarith

end KAM.FieldAssignmentGeometry
