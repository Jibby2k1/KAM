import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Max
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.RosterReadout

open scoped BigOperators

/-- The scores are positive weights, for example exponentials of arbitrary real logits. -/
theorem true_mass_factors (w roster total : ℝ) (hroster : 0 < roster) :
    w / total = (w / roster) * (roster / total) := by
  rw [div_mul_div_comm, mul_comm roster total]
  field_simp [ne_of_gt hroster]

theorem negative_log_mass_factors (q r : ℝ) (hq : 0 < q) (hr : 0 < r) :
    -Real.log (q * r) = -Real.log q - Real.log r := by
  rw [Real.log_mul (ne_of_gt hq) (ne_of_gt hr)]
  ring

/-- The finite vocabulary formulation fixes the roster, including the true token. -/
theorem vocabulary_nll_decomposition {ι : Type*} [Fintype ι]
    (roster : Finset ι) (w : ι → ℝ) (truth : ι)
    (htruth : truth ∈ roster) (hw : ∀ i, 0 < w i) :
    -Real.log (w truth / ∑ i, w i) =
      -Real.log (w truth / ∑ i ∈ roster, w i) -
      Real.log ((∑ i ∈ roster, w i) / ∑ i, w i) := by
  have hr := Finset.sum_pos (fun i _ => hw i) ⟨truth, htruth⟩
  have ht : 0 < ∑ i, w i := Finset.sum_pos (fun i _ => hw i) ⟨truth, Finset.mem_univ truth⟩
  rw [true_mass_factors (w truth) _ _ hr]
  exact negative_log_mass_factors _ _ (div_pos (hw truth) hr) (div_pos hr ht)

/-- The total outside probability is the complement of the roster probability. -/
theorem outside_mass_complement {ι : Type*} [Fintype ι] [DecidableEq ι]
    (roster : Finset ι) (w : ι → ℝ) (ht : 0 < ∑ i, w i) :
    (∑ i ∈ rosterᶜ, w i) / (∑ i, w i) =
      1 - (∑ i ∈ roster, w i) / (∑ i, w i) := by
  have h := Finset.sum_compl_add_sum roster w
  field_simp [ne_of_gt ht]
  linarith

/-- Finite nonempty outside allocations with fixed total and an attained maximum. -/
def HasMax {n : ℕ} (outside : Fin n → ℝ) (M : ℝ) : Prop :=
  (∀ i, outside i ≤ M) ∧ ∃ i, outside i = M

theorem outside_max_exists {n : ℕ} (hn : 0 < n) (outside : Fin n → ℝ) :
    ∃ M, HasMax outside M := by
  let first : Fin n := ⟨0, hn⟩
  obtain ⟨i, _, h⟩ := Finset.exists_max_image Finset.univ outside ⟨first, Finset.mem_univ first⟩
  exact ⟨outside i, fun j => h j (Finset.mem_univ j), i, rfl⟩

theorem outside_max_bounds {n : ℕ} (hn : 0 < n) (outside : Fin n → ℝ) (S M : ℝ)
    (total : ∑ i, outside i = S) (positive : ∀ i, 0 ≤ outside i) (maximum : HasMax outside M) :
    S / (n : ℝ) ≤ M ∧ M ≤ S := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  refine ⟨(div_le_iff₀ hn').mpr ?_, ?_⟩
  · have h : (∑ i, outside i) ≤ ∑ _i : Fin n, M :=
      Finset.sum_le_sum fun i _ => maximum.1 i
    rw [total] at h
    simpa [Finset.sum_const, nsmul_eq_mul, mul_comm] using h
  · obtain ⟨i, hi⟩ := maximum.2
    calc
      M = outside i := hi.symm
      _ ≤ ∑ j, outside j := Finset.single_le_sum (fun j _ => positive j) (Finset.mem_univ i)
      _ = S := total

theorem outside_strictly_below_total {n : ℕ} (hn : 2 ≤ n) (outside : Fin n → ℝ)
    (positive : ∀ i, 0 < outside i) (j : Fin n) : outside j < ∑ i, outside i := by
  have nonempty : (Finset.univ.erase j).Nonempty := by
    rw [← Finset.card_pos, Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ,
      Fintype.card_fin]
    omega
  have rester := Finset.sum_pos (fun i _ => positive i) nonempty
  have hs := Finset.sum_erase_add Finset.univ outside (Finset.mem_univ j)
  linarith

/-- Exact positive outside maximum interval. The equal tail is sufficient for every value. -/
theorem outside_positive_max_iff (n : ℕ) (S M : ℝ) :
    (∃ outside : Fin (n + 2) → ℝ,
      (∀ i, 0 < outside i) ∧ (∑ i, outside i = S) ∧ HasMax outside M) ↔
      S / ((n : ℝ) + 2) ≤ M ∧ M < S := by
  constructor
  · rintro ⟨outside, positive, total, maximum⟩
    have hn : 0 < n + 2 := by omega
    have low := (outside_max_bounds hn outside S M total (fun i => (positive i).le) maximum).1
    obtain ⟨j, hj⟩ := maximum.2
    have up := outside_strictly_below_total (n := n + 2) (by omega) outside positive j
    rw [hj, total] at up
    exact ⟨by simpa only [Nat.cast_add, Nat.cast_ofNat] using low, up⟩
  · rintro ⟨low, high⟩
    have hn : (0 : ℝ) < (n : ℝ) + 1 := by positivity
    have hm : (0 : ℝ) < (n : ℝ) + 2 := by positivity
    have hS : S ≤ M * ((n : ℝ) + 2) := (div_le_iff₀ hm).mp low
    have hM : 0 < M := by
      by_contra hnM
      have nonpos : M ≤ 0 := le_of_not_gt hnM
      linarith [mul_nonpos_of_nonpos_of_nonneg nonpos (show (0 : ℝ) ≤ (n : ℝ) + 1 by positivity)]
    let tail : ℝ := (S - M) / ((n : ℝ) + 1)
    have tailPos : 0 < tail := div_pos (sub_pos.mpr high) hn
    have tailLe : tail ≤ M := (div_le_iff₀ hn).mpr (by linarith)
    let outside : Fin (n + 2) → ℝ := Fin.cons M (fun _ : Fin (n + 1) => tail)
    refine ⟨outside, ?_, ?_, ?_, ⟨0, rfl⟩⟩
    · intro j
      refine Fin.cases hM (fun _ => tailPos) j
    · change (∑ i, Fin.cons M (fun _ : Fin (n + 1) => tail) i) = S
      rw [Fin.sum_cons]
      simp [Finset.sum_const, nsmul_eq_mul, Nat.cast_add, tail]
      field_simp [ne_of_gt hn]
      ring
    · intro j
      refine Fin.cases le_rfl (fun _ => tailLe) j

theorem outside_singleton_exact (outside : Fin 1 → ℝ) (S : ℝ)
    (total : ∑ i, outside i = S) (i : Fin 1) : outside i = S := by
  have eq : i = 0 := Subsingleton.elim _ _
  rwa [Fin.sum_univ_one, ← eq] at total

private theorem positive_mean_below_total (n : ℕ) (S : ℝ) (hS : 0 < S) :
    S / ((n : ℝ) + 2) < S := by
  have hm : (1 : ℝ) < (n : ℝ) + 2 := by linarith [Nat.cast_nonneg (α := ℝ) n]
  apply (div_lt_iff₀ (by linarith : (0 : ℝ) < (n : ℝ) + 2)).mpr
  nlinarith [mul_pos hS (sub_pos.mpr hm)]

/-- Potential strict outside victory requires strict excess over the mean. -/
theorem outside_strict_win_possible_iff (n : ℕ) (S x : ℝ) (hS : 0 < S) :
    (∃ outside : Fin (n + 2) → ℝ,
      (∀ i, 0 < outside i) ∧ (∑ i, outside i = S) ∧ (∀ i, outside i < x)) ↔
      S / ((n : ℝ) + 2) < x := by
  constructor
  · rintro ⟨outside, positive, total, below⟩
    obtain ⟨M, maximum⟩ := outside_max_exists (n := n + 2) (by omega) outside
    obtain ⟨i, hi⟩ := maximum.2
    have hlow := ((outside_positive_max_iff n S M).mp ⟨outside, positive, total, maximum⟩).1
    exact hlow.trans_lt (hi ▸ below i)
  · intro h
    let mean : ℝ := S / ((n : ℝ) + 2)
    have hmean : mean < S := positive_mean_below_total n S hS
    obtain ⟨outside, positive, total, maximum⟩ :=
      (outside_positive_max_iff n S mean).mpr ⟨le_rfl, hmean⟩
    exact ⟨outside, positive, total, fun i => (maximum.1 i).trans_lt h⟩

/-- Potential strict outside loss persists all the way up to the outside total. -/
theorem outside_strict_loss_possible_iff (n : ℕ) (S x : ℝ) (hS : 0 < S) :
    (∃ outside : Fin (n + 2) → ℝ,
      (∀ i, 0 < outside i) ∧ (∑ i, outside i = S) ∧ (∃ i, x < outside i)) ↔
      x < S := by
  constructor
  · rintro ⟨outside, positive, total, i, hi⟩
    apply hi.trans
    rw [← total]
    exact outside_strictly_below_total (by omega) outside positive i
  · intro h
    let mean : ℝ := S / ((n : ℝ) + 2)
    have hmean : mean < S := positive_mean_below_total n S hS
    have hmax : max x mean < S := max_lt h hmean
    let M : ℝ := (max x mean + S) / 2
    have lo : mean ≤ M := (le_max_right x mean).trans (by dsimp [M]; linarith)
    have hi : M < S := by dsimp [M]; linarith
    obtain ⟨outside, positive, total, _, i, attained⟩ :=
      (outside_positive_max_iff n S M).mpr ⟨lo, hi⟩
    refine ⟨outside, positive, total, i, ?_⟩
    rw [attained]
    have hbetween : max x mean < M := by dsimp [M]; linarith
    exact (le_max_left x mean).trans_lt hbetween

/-- Equality with the outside maximum is possible precisely on the attainable interval. -/
theorem outside_top_tie_possible_iff (n : ℕ) (S x : ℝ) :
    (∃ outside : Fin (n + 2) → ℝ, (∀ i, 0 < outside i) ∧ (∑ i, outside i = S) ∧
      (∀ i, outside i ≤ x) ∧ (∃ i, outside i = x)) ↔
      S / ((n : ℝ) + 2) ≤ x ∧ x < S := by
  exact outside_positive_max_iff n S x

/-- At the averaging boundary, a top tie forces the unique uniform allocation. -/
theorem outside_average_boundary_uniform {n : ℕ} (outside : Fin n → ℝ) (x : ℝ)
    (total : ∑ i, outside i = (n : ℝ) * x) (below : ∀ i, outside i ≤ x) :
    ∀ i, outside i = x := by
  intro i
  by_contra h
  have strict : outside i < x := lt_of_le_of_ne (below i) h
  have hsum : (∑ j, outside j) < ∑ _j : Fin n, x :=
    Finset.sum_lt_sum (fun j _ => below j) ⟨i, Finset.mem_univ i, strict⟩
  rw [total] at hsum
  simp [Finset.sum_const, nsmul_eq_mul] at hsum

/-- A strict certificate against outside tokens still requires a within-roster win. -/
theorem strict_full_ranking_iff {ι : Type*} (roster : Finset ι) (w : ι → ℝ)
    (truth : ι) (member : truth ∈ roster) :
    (∀ i, i ≠ truth → w i < w truth) ↔
      (∀ i ∈ roster, i ≠ truth → w i < w truth) ∧ (∀ i ∉ roster, w i < w truth) := by
  constructor
  · intro h
    exact ⟨fun i _ hi => h i hi, fun i hi => h i (fun eq => hi (eq ▸ member))⟩
  · rintro ⟨inside, outside⟩ i hi
    by_cases h : i ∈ roster
    · exact inside i h hi
    · exact outside i h

/-- If only nonnegativity is imposed, the upper endpoint is attainable by concentration. -/
theorem outside_nonnegative_max_iff (n : ℕ) (S M : ℝ) (hS : 0 ≤ S) :
    (∃ outside : Fin (n + 2) → ℝ,
      (∀ i, 0 ≤ outside i) ∧ (∑ i, outside i = S) ∧ HasMax outside M) ↔
      S / ((n : ℝ) + 2) ≤ M ∧ M ≤ S := by
  constructor
  · rintro ⟨outside, nonneg, total, maximum⟩
    have bound := outside_max_bounds (n := n + 2) (by omega) outside S M total nonneg maximum
    simpa only [Nat.cast_add, Nat.cast_ofNat] using bound
  · rintro ⟨low, high⟩
    rcases lt_or_eq_of_le high with h | h
    · obtain ⟨outside, positive, total, maximum⟩ := (outside_positive_max_iff n S M).mpr ⟨low, h⟩
      exact ⟨outside, fun i => (positive i).le, total, maximum⟩
    · subst M
      let outside : Fin (n + 2) → ℝ := Fin.cons S (0 : Fin (n + 1) → ℝ)
      refine ⟨outside, ?_, ?_, ?_, 0, rfl⟩
      · intro i
        exact Fin.cases hS (fun _ => le_rfl) i
      · change (∑ i, Fin.cons S (0 : Fin (n + 1) → ℝ) i) = S
        simp [Fin.sum_cons]
      · intro i
        exact Fin.cases le_rfl (fun _ => hS) i

/-- Below the outside average, at least one outside token beats the truth in every allocation. -/
theorem outside_forces_loss_below_mean {n : ℕ} (hn : 0 < n) (outside : Fin n → ℝ) (S x : ℝ)
    (total : ∑ i, outside i = S) (nonneg : ∀ i, 0 ≤ outside i)
    (below : x < S / (n : ℝ)) : ∃ i, x < outside i := by
  obtain ⟨M, maximum⟩ := outside_max_exists hn outside
  obtain ⟨i, hi⟩ := maximum.2
  exact ⟨i, hi.symm ▸ below.trans_le (outside_max_bounds hn outside S M total nonneg maximum).1⟩

/-- Strict excess over outside total certifies victory even if zero outside weights are allowed. -/
theorem outside_forces_win_above_total {n : ℕ} (outside : Fin n → ℝ) (S x : ℝ)
    (total : ∑ i, outside i = S) (nonneg : ∀ i, 0 ≤ outside i) (above : S < x) :
    ∀ i, outside i < x := by
  intro i
  have le : outside i ≤ ∑ j, outside j :=
    Finset.single_le_sum (fun j _ => nonneg j) (Finset.mem_univ i)
  rw [total] at le
  exact le.trans_lt above

/-- For at least two positive outside weights, equality with the total already guarantees a win. -/
theorem outside_forces_win_at_total {n : ℕ} (hn : 2 ≤ n) (outside : Fin n → ℝ) (S x : ℝ)
    (total : ∑ i, outside i = S) (positive : ∀ i, 0 < outside i)
    (above : S ≤ x) : ∀ i, outside i < x := by
  intro i
  have lt := outside_strictly_below_total hn outside positive i
  rw [total] at lt
  exact lt.trans_le above

/-- Two normalized vocabularies agree on every code mass and reverse strict global victory. -/
theorem fixed_roster_strict_reversal {α : Type*} [Fintype α]
    (n : ℕ) (code : α → ℝ) (truth : α) (r : ℝ)
    (positive : ∀ i, 0 < code i) (roster_mass : ∑ i, code i = r)
    (within : ∀ i, i ≠ truth → code i < code truth)
    (low : (1 - r) / ((n : ℝ) + 2) < code truth) (high : code truth < 1 - r) :
    ∃ win fail : α ⊕ Fin (n + 2) → ℝ,
      (∀ i, win (Sum.inl i) = code i ∧ fail (Sum.inl i) = code i) ∧
      (∀ j, 0 < win j ∧ 0 < fail j) ∧
      (∑ j, win j = 1) ∧ (∑ j, fail j = 1) ∧
      (∀ j, j ≠ Sum.inl truth → win j < win (Sum.inl truth)) ∧
      (∃ j : Fin (n + 2), fail (Sum.inl truth) < fail (Sum.inr j)) := by
  have hS : 0 < 1 - r := (positive truth).trans high
  obtain ⟨w, wp, wt, ww⟩ :=
    (outside_strict_win_possible_iff n (1 - r) (code truth) hS).mpr low
  obtain ⟨f, fp, ft, i, fw⟩ :=
    (outside_strict_loss_possible_iff n (1 - r) (code truth) hS).mpr high
  refine ⟨Sum.elim code w, Sum.elim code f, fun _ => ⟨rfl, rfl⟩, ?_, ?_, ?_, ?_, i, fw⟩
  · rintro (j | j)
    · exact ⟨positive j, positive j⟩
    · exact ⟨wp j, fp j⟩
  · rw [Fintype.sum_sum_type]
    change (∑ j, code j) + ∑ j, w j = 1
    rw [roster_mass, wt]
    ring
  · rw [Fintype.sum_sum_type]
    change (∑ j, code j) + ∑ j, f j = 1
    rw [roster_mass, ft]
    ring
  · rintro (j | j) hj
    · exact within j (fun eq => hj (congrArg Sum.inl eq))
    · exact ww j

/-- With exact equal weights, a deterministic low-ID tie is a separate ordering condition. -/
theorem lower_id_stable_win_iff {n : ℕ} (truth : Fin n) (w : Fin n → ℝ) :
    (∀ i, i ≠ truth → (w i < w truth ∨ (w i = w truth ∧ truth < i))) ↔
      (∀ i, w i ≤ w truth) ∧ (∀ i, i < truth → w i < w truth) := by
  constructor
  · intro h
    refine ⟨?_, ?_⟩
    · intro i
      by_cases e : i = truth
      · rw [e]
      · rcases h i e with lt | ⟨eq, _⟩
        · exact lt.le
        · exact eq.le
    · intro i lt
      rcases h i (ne_of_lt lt) with ok | ⟨_, impossible⟩
      · exact ok
      · exact False.elim (not_lt_of_ge lt.le impossible)
  · rintro ⟨winner, earlier⟩ i ne
    rcases lt_or_eq_of_le (winner i) with lt | eq
    · exact Or.inl lt
    · refine Or.inr ⟨eq, ?_⟩
      rcases lt_or_gt_of_ne ne with bad | good
      · exact False.elim ((ne_of_lt (earlier i bad)) eq)
      · exact good

end KAM.RosterReadout
