import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Extremal drift for a uniform read of distinct coordinate positions.

The supplied displacement vector is sorted in nondecreasing order. A read is
a finite subset of positions with equal coefficients. Repeated displacement
values are allowed because positions, rather than values, identify the subset.
-/

noncomputable section

namespace KAM.UniformReadDrift

open scoped BigOperators

variable {n k : ℕ}

private def firstEmbedding (valid : k ≤ n) : Fin k ↪ Fin n where
  toFun i := ⟨i.val, lt_of_lt_of_le i.isLt valid⟩
  inj' _ _ equal := by
    apply Fin.ext
    exact congrArg (fun v : Fin n => v.val) equal

private def lastEmbedding (valid : k ≤ n) : Fin k ↪ Fin n where
  toFun i := ⟨n - k + i.val, by have hi := i.isLt; omega⟩
  inj' i j equal := by
    have heq : n - k + i.val = n - k + j.val := congrArg Fin.val equal
    exact Fin.ext (Nat.add_left_cancel heq)

def firstPositions (valid : k ≤ n) : Finset (Fin n) :=
  Finset.univ.map (firstEmbedding valid)

def lastPositions (valid : k ≤ n) : Finset (Fin n) :=
  Finset.univ.map (lastEmbedding valid)

theorem first_positions_card (valid : k ≤ n) : (firstPositions valid).card = k := by
  simp [firstPositions]

theorem last_positions_card (valid : k ≤ n) : (lastPositions valid).card = k := by
  simp [lastPositions]

theorem mem_first_positions (valid : k ≤ n) (i : Fin n) :
    i ∈ firstPositions valid ↔ i.val < k := by
  unfold firstPositions
  rw [Finset.mem_map]
  constructor
  · rintro ⟨j, _, rfl⟩
    exact j.isLt
  · intro remaining
    exact ⟨⟨i.val, remaining⟩, Finset.mem_univ _, Fin.ext rfl⟩

theorem mem_last_positions (valid : k ≤ n) (i : Fin n) :
    i ∈ lastPositions valid ↔ n - k ≤ i.val := by
  unfold lastPositions
  rw [Finset.mem_map]
  constructor
  · rintro ⟨j, _, rfl⟩
    exact Nat.le_add_right _ _
  · intro remaining
    have small : i.val - (n - k) < k := by have hi := i.isLt; omega
    refine ⟨⟨i.val - (n-k), small⟩, Finset.mem_univ _, Fin.ext ?_⟩
    change n - k + (i.val - (n - k)) = i.val
    omega

def selectedSum (x : Fin n → ℝ) (s : Finset (Fin n)) : ℝ := ∑ i ∈ s, x i

private theorem sum_le_of_separator (x : Fin n → ℝ) (a b : Finset (Fin n)) (threshold : ℝ)
    (card : a.card = b.card)
    (below : ∀ i ∈ a \ b, x i ≤ threshold) (above : ∀ i ∈ b \ a, threshold ≤ x i) :
    selectedSum x a ≤ selectedSum x b := by
  have cardDiff := Finset.card_sdiff_eq_card_sdiff_iff.mpr card
  have ha : (∑ i ∈ a \ b, x i) ≤ ∑ _ ∈ a \ b, threshold := Finset.sum_le_sum below
  have hb : (∑ _ ∈ b \ a, threshold) ≤ ∑ i ∈ b \ a, x i := Finset.sum_le_sum above
  rw [Finset.sum_const, cardDiff, ← Finset.sum_const] at ha
  have hdiff := sub_nonpos.mpr (ha.trans hb)
  rw [Finset.sum_sdiff_sub_sum_sdiff] at hdiff
  exact sub_nonpos.mp hdiff

/-- The first and last (k) positions attain the lower and upper sums.
The statement also covers the empty subset and the whole vector. -/
theorem selected_sum_between_ends (x : Fin n → ℝ) (sorted : Monotone x) (valid : k ≤ n)
    (s : Finset (Fin n)) (card : s.card = k) :
    selectedSum x (firstPositions valid) ≤ selectedSum x s ∧
      selectedSum x s ≤ selectedSum x (lastPositions valid) := by
  by_cases empty : k = 0
  · have firstEmpty := Finset.card_eq_zero.mp ((first_positions_card valid).trans empty)
    have lastEmpty := Finset.card_eq_zero.mp ((last_positions_card valid).trans empty)
    rw [Finset.card_eq_zero.mp (card.trans empty), firstEmpty, lastEmpty]
    exact ⟨le_rfl, le_rfl⟩
  · let lower : Fin n := ⟨k - 1, by omega⟩
    let upper : Fin n := ⟨n - k, by omega⟩
    constructor
    · refine sum_le_of_separator x (firstPositions valid) s (x lower)
        ((first_positions_card valid).trans card.symm) ?_ ?_
      · intro i hi
        have first := (mem_first_positions valid i).mp (Finset.mem_sdiff.mp hi).1
        apply sorted
        change i.val ≤ k - 1
        omega
      · intro i hi
        have notFirst : ¬ i.val < k := (Finset.mem_sdiff.mp hi).2 ∘ (mem_first_positions valid i).mpr
        apply sorted
        change k - 1 ≤ i.val
        omega
    · refine sum_le_of_separator x s (lastPositions valid) (x upper)
        (card.trans (last_positions_card valid).symm) ?_ ?_
      · intro i hi
        have notLast : ¬ n - k ≤ i.val := (Finset.mem_sdiff.mp hi).2 ∘ (mem_last_positions valid i).mpr
        apply sorted
        change i.val ≤ n - k
        omega
      · intro i hi
        exact sorted ((mem_last_positions valid i).mp (Finset.mem_sdiff.mp hi).1)

def uniformMean (x : Fin n → ℝ) (s : Finset (Fin n)) : ℝ :=
  selectedSum x s / (s.card : ℝ)

def absoluteMeanCeiling (x : Fin n → ℝ) (valid : k ≤ n) : ℝ :=
  max |selectedSum x (firstPositions valid)| |selectedSum x (lastPositions valid)| / (k : ℝ)

/-- The signed drift interval for a uniform fixed-size read. -/
theorem uniform_mean_between_ends (x : Fin n → ℝ) (sorted : Monotone x) (valid : k ≤ n)
    (s : Finset (Fin n)) (card : s.card = k) :
    uniformMean x (firstPositions valid) ≤ uniformMean x s ∧
      uniformMean x s ≤ uniformMean x (lastPositions valid) := by
  obtain ⟨low, high⟩ := selected_sum_between_ends x sorted valid s card
  simp only [uniformMean, card, first_positions_card, last_positions_card]
  exact ⟨div_le_div_of_nonneg_right low (Nat.cast_nonneg _),
    div_le_div_of_nonneg_right high (Nat.cast_nonneg _)⟩

/-- The larger absolute endpoint sum, divided by the read width, is a universal
drift bound for all equal-weight reads of (k) distinct positions. -/
theorem uniform_mean_absolute_bound (x : Fin n → ℝ) (sorted : Monotone x) (valid : k ≤ n)
    (s : Finset (Fin n)) (card : s.card = k) :
    |uniformMean x s| ≤ absoluteMeanCeiling x valid := by
  obtain ⟨low, high⟩ := selected_sum_between_ends x sorted valid s card
  rw [uniformMean, card, abs_div, abs_of_nonneg (Nat.cast_nonneg k : 0 ≤ (k : ℝ)), absoluteMeanCeiling]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg k)
  apply abs_le.mpr
  exact ⟨(neg_le_neg (le_max_left _ _)).trans ((neg_abs_le _).trans low),
    high.trans ((le_abs_self _).trans (le_max_right _ _))⟩

/-- At least one of the two explicit endpoint subsets attains the bound. -/
theorem uniform_mean_absolute_bound_attained (x : Fin n → ℝ) (valid : k ≤ n) :
    ∃ s : Finset (Fin n), s.card = k ∧
      (s = firstPositions valid ∨ s = lastPositions valid) ∧
      |uniformMean x s| = absoluteMeanCeiling x valid := by
  rcases le_total |selectedSum x (firstPositions valid)| |selectedSum x (lastPositions valid)| with h | h
  · refine ⟨lastPositions valid, last_positions_card valid, Or.inr rfl, ?_⟩
    rw [uniformMean, last_positions_card, abs_div, abs_of_nonneg (Nat.cast_nonneg k : 0 ≤ (k : ℝ)),
        absoluteMeanCeiling, max_eq_right h]
  · refine ⟨firstPositions valid, first_positions_card valid, Or.inl rfl, ?_⟩
    rw [uniformMean, first_positions_card, abs_div, abs_of_nonneg (Nat.cast_nonneg k : 0 ≤ (k : ℝ)),
        absoluteMeanCeiling, max_eq_left h]

/-- An old balanced bank imposes a stronger shared-part bound for a read
that uses exactly one new address. Every old uniform (k)-subset must
obey the given absolute mean budget. -/
theorem one_new_address_shared_mean_bound (x : Fin n → ℝ) (cap : ℝ) (inside : k < n)
    (shared : Finset (Fin n)) (sharedCount : shared.card + 1 = k)
    (balanced : selectedSum x Finset.univ = 0)
    (budget : ∀ s : Finset (Fin n), s.card = k → |uniformMean x s| ≤ cap) :
    |selectedSum x shared / (k : ℝ)| ≤
      cap * ((n - k + 1 : ℕ) : ℝ) / ((n - k : ℕ) : ℝ) := by
  let outside : Finset (Fin n) := Finset.univ \ shared
  have nk : 0 < n - k := by omega
  have kpos : 0 < (k : ℝ) := Nat.cast_pos.mpr (by omega)
  have nkpos : 0 < ((n - k : ℕ) : ℝ) := Nat.cast_pos.mpr nk
  have outsideCount : outside.card = n - k + 1 := by
    unfold outside
    rw [Finset.card_sdiff (Finset.subset_univ shared), Finset.card_univ, Fintype.card_fin]
    omega
  let share := selectedSum x shared
  have balanceDiff : (∑ j ∈ outside, x j) = -share := by
    have split : (∑ j ∈ outside, x j) + (∑ j ∈ shared, x j) = ∑ j : Fin n, x j :=
      Finset.sum_sdiff (Finset.subset_univ shared)
    change (∑ j : Fin n, x j) = 0 at balanced
    change (∑ j ∈ outside, x j) = -(∑ j ∈ shared, x j)
    linarith
  have eachOutside (j : Fin n) (hj : j ∈ outside) : |share + x j| ≤ (k : ℝ) * cap := by
    have noShared := (Finset.mem_sdiff.mp hj).2
    have filledCount : (insert j shared).card = k := by
      rw [Finset.card_insert_of_notMem noShared, sharedCount]
    have covered := budget (insert j shared) filledCount
    rw [uniformMean, filledCount, selectedSum, Finset.sum_insert noShared, abs_div, abs_of_pos kpos] at covered
    have bound := (div_le_iff₀ kpos).mp covered
    simpa only [share, selectedSum, add_comm (x j), mul_comm cap] using bound
  have summed : |∑ j ∈ outside, (share + x j)| ≤ (outside.card : ℝ) * ((k : ℝ) * cap) := by
    calc
      _ ≤ ∑ j ∈ outside, |share + x j| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _ ∈ outside, (k : ℝ) * cap := Finset.sum_le_sum eachOutside
      _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]
  have collapsed : (∑ j ∈ outside, (share + x j)) = ((n - k : ℕ) : ℝ) * share := by
    rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, balanceDiff, outsideCount, Nat.cast_add, Nat.cast_one]
    ring
  rw [collapsed, outsideCount, abs_mul, abs_of_pos nkpos] at summed
  have scaled : |share| ≤ ((n - k + 1 : ℕ) : ℝ) * ((k : ℝ) * cap) / ((n - k : ℕ) : ℝ) :=
    (le_div_iff₀ nkpos).mpr (by simpa only [mul_comm |share|] using summed)
  rw [abs_div, abs_of_pos kpos]
  apply (div_le_iff₀ kpos).mpr
  change |share| ≤ _
  convert scaled using 1
  ring

/-- When (0 < k < n), exact preservation of all uniform (k)-reads
forces every coordinate displacement to vanish. -/
theorem all_uniform_means_zero_forces_zero (x : Fin n → ℝ) (positive : 0 < k) (inside : k < n)
    (allZero : ∀ s : Finset (Fin n), s.card = k → uniformMean x s = 0) :
    ∀ i : Fin n, x i = 0 := by
  have castNonzero : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr positive.ne'
  have sumZero (s : Finset (Fin n)) (card : s.card = k) : selectedSum x s = 0 := by
    have h := allZero s card
    rw [uniformMean, card] at h
    exact (div_eq_zero_iff.mp h).resolve_right castNonzero
  have same (i j : Fin n) : x i = x j := by
    by_cases identical : i = j
    · rw [identical]
    · let remaining : Finset (Fin n) := (Finset.univ.erase i).erase j
      have jValid : j ∈ (Finset.univ : Finset (Fin n)).erase i :=
        Finset.mem_erase.mpr ⟨Ne.symm identical, Finset.mem_univ _⟩
      have count : remaining.card = n - 2 := by
        unfold remaining
        rw [Finset.card_erase_of_mem jValid, Finset.card_erase_of_mem (Finset.mem_univ i),
            Finset.card_univ, Fintype.card_fin]
        omega
      have need : k-1 ≤ remaining.card := by omega
      obtain ⟨common, subset, commonCount⟩ := Finset.exists_subset_card_eq need
      have notI : i ∉ common := fun h =>
        (Finset.notMem_erase i _) (Finset.erase_subset _ _ (subset h))
      have notJ : j ∉ common := fun h => (Finset.notMem_erase j _) (subset h)
      have addI : (insert i common).card = k := by
        rw [Finset.card_insert_of_notMem notI, commonCount]
        omega
      have addJ : (insert j common).card = k := by
        rw [Finset.card_insert_of_notMem notJ, commonCount]
        omega
      have hi := sumZero _ addI
      have hj := sumZero _ addJ
      rw [selectedSum, Finset.sum_insert notI] at hi
      rw [selectedSum, Finset.sum_insert notJ] at hj
      linarith
  intro i
  let positions := firstPositions (Nat.le_of_lt inside)
  have count : positions.card = k := first_positions_card _
  have h := sumZero positions count
  have constant : (∑ j ∈ positions, x j) = (∑ _ ∈ positions, x i) :=
    Finset.sum_congr rfl (fun j _ => same j i)
  rw [selectedSum, constant, Finset.sum_const, nsmul_eq_mul, count] at h
  exact (mul_eq_zero.mp h).resolve_left castNonzero

end KAM.UniformReadDrift
