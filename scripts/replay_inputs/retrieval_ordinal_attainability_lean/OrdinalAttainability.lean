import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace KAM.OrdinalAttainability

variable {Key : Type*} {M N : ℕ}

/-- Reconstruct the complete score preorder from a rank, including its exact ties. -/
def RowPreserves (r : Key → Fin M) (s : Key → ℝ) : Prop :=
  ∀ x y, s x ≤ s y ↔ r x ≤ r y

/-- Every first-exclusive key has strictly larger signed difference than every second-exclusive key. -/
def Wins (A B : Finset Key) (s₁ s₂ : Key → ℝ) : Prop :=
  ∀ a ∈ A, ∀ b ∈ B, s₁ b - s₂ b < s₁ a - s₂ a

/-- A forbidden pair is weakly in the wrong direction in both original rows. -/
def HasForbiddenPair (A B : Finset Key) (r₁ : Key → Fin M) (r₂ : Key → Fin N) : Prop :=
  ∃ a ∈ A, ∃ b ∈ B, r₁ a ≤ r₁ b ∧ r₂ b ≤ r₂ a

/-- A strictly increasing numeric map exactly recovers non-strict order. -/
theorem row_preserves_of_strictMono (r : Key → Fin M) (f : Fin M → ℝ)
    (h : StrictMono f) : RowPreserves r (fun x => f (r x)) := by
  intro x y
  exact h.le_iff_le

/-- The weak-order certificate recovers each strict comparison and each exact tie. -/
theorem row_reconstructs_strict_and_ties (r : Key → Fin M) (s : Key → ℝ)
    (h : RowPreserves r s) (x y : Key) :
    (s x < s y ↔ r x < r y) ∧ (s x = s y ↔ r x = r y) := by
  constructor
  · rw [lt_iff_le_not_ge, lt_iff_le_not_ge, h x y, h y x]
  · rw [le_antisymm_iff, le_antisymm_iff, h x y, h y x]

/-- The same fixed index tie-break yields exactly the same ranking comparator. -/
theorem row_reconstructs_stable_comparator (r : Key → Fin M) (s : Key → ℝ)
    (h : RowPreserves r s) (earlier : Key → Key → Prop) (x y : Key) :
    (s y < s x ∨ (s y = s x ∧ earlier x y)) ↔
      (r y < r x ∨ (r y = r x ∧ earlier x y)) := by
  rw [(row_reconstructs_strict_and_ties r s h y x).1,
    (row_reconstructs_strict_and_ties r s h y x).2]

/-- A rank-preserving score is recovered exactly by a level map on realized ranks. -/
theorem row_reconstruction_factors (r : Key → Fin M) (s : Key → ℝ) (h : RowPreserves r s) :
    ∃ f : Fin M → ℝ, (∀ x, f (r x) = s x) ∧
      ∀ i j, (∃ x, r x = i) → (∃ y, r y = j) → (f i < f j ↔ i < j) := by
  classical
  let f (i : Fin M) : ℝ := if w : ∃ x, r x = i then s (Classical.choose w) else 0
  have reconstruct (x : Key) : f (r x) = s x := by
    unfold f
    split
    · next witness =>
        exact (row_reconstructs_strict_and_ties r s h (Classical.choose witness) x).2.mpr
          (Classical.choose_spec witness)
    · next absence => exact (absence ⟨x, rfl⟩).elim
  refine ⟨f, reconstruct, ?_⟩
  rintro i j ⟨x, rfl⟩ ⟨y, rfl⟩
  rw [reconstruct x, reconstruct y]
  exact (row_reconstructs_strict_and_ties r s h x y).1

/-- The obstruction survives every rank-and-tie-preserving recoding. -/
theorem forbidden_pair_precludes_wins (A B : Finset Key) (r₁ : Key → Fin M)
    (r₂ : Key → Fin N) (s₁ s₂ : Key → ℝ)
    (h₁ : RowPreserves r₁ s₁) (h₂ : RowPreserves r₂ s₂)
    (bad : HasForbiddenPair A B r₁ r₂) : ¬ Wins A B s₁ s₂ := by
  rintro h
  obtain ⟨a, ha, b, hb, hLeft, hRight⟩ := bad
  have left := (h₁ a b).mpr hLeft
  have right := (h₂ b a).mpr hRight
  linarith [h a ha b hb]

/-- The largest integer first-row level among second-exclusive keys with second rank at most j.
The supremum in natural numbers is zero when the contributing set is empty. -/
def prefixMax (B : Finset Key) (r₁ : Key → Fin M) (r₂ : Key → Fin (N + 1))
    (j : Fin (N + 1)) : ℕ :=
  (B.filter fun b => r₂ b ≤ j).sup fun b => (r₁ b).val + 1

/-- More second-row rank levels can only increase the prefix maximum. -/
theorem prefixMax_monotone (B : Finset Key) (r₁ : Key → Fin M) (r₂ : Key → Fin (N + 1)) :
    Monotone (prefixMax B r₁ r₂) := by
  intro j k hjk
  unfold prefixMax
  apply Finset.sup_mono
  intro b hb
  rcases Finset.mem_filter.mp hb with ⟨hB, hRank⟩
  exact Finset.mem_filter.mpr ⟨hB, hRank.trans hjk⟩

noncomputable def firstLevel (j : Fin M) : ℝ :=
  (j.val : ℝ) + 1

noncomputable def bump (j : Fin (N + 1)) : ℝ :=
  ((j.val : ℝ) + 1) / ((N : ℝ) + 2)

noncomputable def secondLevel (B : Finset Key) (r₁ : Key → Fin M)
    (r₂ : Key → Fin (N + 1)) (j : Fin (N + 1)) : ℝ :=
  (prefixMax B r₁ r₂ j : ℝ) + bump j

/-- The pinned linear first rank levels are strictly increasing. -/
theorem firstLevel_strictMono : StrictMono (firstLevel : Fin M → ℝ) := by
  intro j k hjk
  change j.val < k.val at hjk
  have h : (j.val : ℝ) < (k.val : ℝ) := by exact_mod_cast hjk
  unfold firstLevel
  linarith

/-- The fractional tie-free perturbation lies strictly between zero and one. -/
theorem bump_unit_interval (j : Fin (N + 1)) : 0 < bump j ∧ bump j < 1 := by
  have hdenom : 0 < (N : ℝ) + 2 := by positivity
  have hval : j.val < N + 1 := j.isLt
  have hc : (j.val : ℝ) < (N : ℝ) + 1 := by exact_mod_cast hval
  unfold bump
  constructor
  · exact div_pos (by positivity) hdenom
  · apply (div_lt_iff₀ hdenom).mpr
    linarith

/-- The second numeric reexpression is strictly increasing across all finite rank levels. -/
theorem secondLevel_strictMono (B : Finset Key) (r₁ : Key → Fin M) (r₂ : Key → Fin (N + 1)) :
    StrictMono (secondLevel B r₁ r₂) := by
  intro j k hjk
  have mono := prefixMax_monotone B r₁ r₂ hjk.le
  have hmax : (prefixMax B r₁ r₂ j : ℝ) ≤ (prefixMax B r₁ r₂ k : ℝ) := by exact_mod_cast mono
  have hdenom : 0 < (N : ℝ) + 2 := by positivity
  change j.val < k.val at hjk
  have hval : (j.val : ℝ) < (k.val : ℝ) := by exact_mod_cast hjk
  have inc : bump j < bump k := by
    unfold bump
    apply (div_lt_div_iff_of_pos_right hdenom).mpr
    linarith
  unfold secondLevel
  linarith

/-- The explicit reconstruction puts every second-exclusive key strictly below zero difference. -/
theorem constructed_negative (B : Finset Key) (r₁ : Key → Fin M)
    (r₂ : Key → Fin (N + 1)) (b : Key) (hb : b ∈ B) :
    firstLevel (r₁ b) - secondLevel B r₁ r₂ (r₂ b) < 0 := by
  have belong : b ∈ B.filter (fun x => r₂ x ≤ r₂ b) :=
    Finset.mem_filter.mpr ⟨hb, le_rfl⟩
  have below : (r₁ b).val + 1 ≤ prefixMax B r₁ r₂ (r₂ b) :=
    Finset.le_sup (f := fun x => (r₁ x).val + 1) belong
  have casted : ((r₁ b).val : ℝ) + 1 ≤ (prefixMax B r₁ r₂ (r₂ b) : ℝ) := by
    exact_mod_cast below
  unfold firstLevel secondLevel
  linarith [(bump_unit_interval (r₂ b)).1]

/-- No forbidden pair puts the whole prefix maximum at or below the integer part of a positive key. -/
theorem constructed_positive (A B : Finset Key) (r₁ : Key → Fin M)
    (r₂ : Key → Fin (N + 1)) (good : ¬ HasForbiddenPair A B r₁ r₂) (a : Key) (ha : a ∈ A) :
    0 < firstLevel (r₁ a) - secondLevel B r₁ r₂ (r₂ a) := by
  have above : prefixMax B r₁ r₂ (r₂ a) ≤ (r₁ a).val := by
    unfold prefixMax
    apply Finset.sup_le
    intro b hb
    rcases Finset.mem_filter.mp hb with ⟨hB, h₂⟩
    have less : r₁ b < r₁ a := lt_of_not_ge fun h₁ => good ⟨a, ha, b, hB, h₁, h₂⟩
    change (r₁ b).val < (r₁ a).val at less
    exact less
  have casted : (prefixMax B r₁ r₂ (r₂ a) : ℝ) ≤ ((r₁ a).val : ℝ) := by exact_mod_cast above
  unfold firstLevel secondLevel
  linarith [(bump_unit_interval (r₂ a)).2]

/-- The stronger constructive witness separates the signed differences at the fixed threshold zero. -/
theorem explicit_zero_separator (A B : Finset Key) (r₁ : Key → Fin M)
    (r₂ : Key → Fin (N + 1)) (good : ¬ HasForbiddenPair A B r₁ r₂) :
    RowPreserves r₁ (fun x => firstLevel (r₁ x)) ∧
      RowPreserves r₂ (fun x => secondLevel B r₁ r₂ (r₂ x)) ∧
      (∀ a ∈ A, 0 < firstLevel (r₁ a) - secondLevel B r₁ r₂ (r₂ a)) ∧
      (∀ b ∈ B, firstLevel (r₁ b) - secondLevel B r₁ r₂ (r₂ b) < 0) :=
  ⟨row_preserves_of_strictMono r₁ _ firstLevel_strictMono,
    row_preserves_of_strictMono r₂ _ (secondLevel_strictMono B r₁ r₂),
    constructed_positive A B r₁ r₂ good, constructed_negative B r₁ r₂⟩

/-- Some joint strict directional reexpression exists exactly when no cross-class forbidden pair exists. -/
theorem exists_ordinal_wins_iff (A B : Finset Key) (r₁ : Key → Fin M)
    (r₂ : Key → Fin (N + 1)) :
    (∃ s₁ s₂, RowPreserves r₁ s₁ ∧ RowPreserves r₂ s₂ ∧ Wins A B s₁ s₂) ↔
      ¬ HasForbiddenPair A B r₁ r₂ := by
  constructor
  · rintro ⟨s₁, s₂, h₁, h₂, success⟩ bad
    exact forbidden_pair_precludes_wins A B r₁ r₂ s₁ s₂ h₁ h₂ bad success
  · intro good
    obtain ⟨h₁, h₂, pos, neg⟩ := explicit_zero_separator A B r₁ r₂ good
    refine ⟨_, _, h₁, h₂, ?_⟩
    intro a ha b hb
    exact (neg b hb).trans (pos a ha)

/-- The same criterion holds for maps strictly increasing over every rank level. -/
theorem exists_strict_rank_maps_iff (A B : Finset Key) (r₁ : Key → Fin M)
    (r₂ : Key → Fin (N + 1)) :
    (∃ (f : Fin M → ℝ) (g : Fin (N + 1) → ℝ), StrictMono f ∧ StrictMono g ∧
        Wins A B (fun x => f (r₁ x)) (fun x => g (r₂ x))) ↔ ¬ HasForbiddenPair A B r₁ r₂ := by
  constructor
  · rintro ⟨f, g, hf, hg, success⟩
    exact (exists_ordinal_wins_iff A B r₁ r₂).mp
      ⟨_, _, row_preserves_of_strictMono r₁ f hf, row_preserves_of_strictMono r₂ g hg, success⟩
  · intro good
    refine ⟨firstLevel, secondLevel B r₁ r₂, firstLevel_strictMono, secondLevel_strictMono B r₁ r₂, ?_⟩
    intro a ha b hb
    exact (constructed_negative B r₁ r₂ b hb).trans (constructed_positive A B r₁ r₂ good a ha)

noncomputable def rivalFirst (i : Fin 3) : ℝ :=
  if i = 0 then 1 else if i = 1 then -2 else 0

noncomputable def rivalSecond (i : Fin 3) : ℝ :=
  if i = 0 then 2 else if i = 1 then -1 else 0

noncomputable def rivalRecodedFirst (i : Fin 3) : ℝ :=
  if i = 0 then 3 else if i = 1 then -1 / 2 else 0

/-- The E498 shared-rival example cannot satisfy both comparisons at any positive linear row scales. -/
theorem shared_rival_no_linear_rescaling (α β : ℝ) (hα : 0 < α) (hβ : 0 < β) :
    ¬ Wins ({0, 1} : Finset (Fin 3)) {2}
      (fun i => α * rivalFirst i) (fun i => β * rivalSecond i) := by
  intro h
  have a := h 0 (by simp) 2 (by simp)
  have b := h 1 (by simp) 2 (by simp)
  have h20 : (2 : Fin 3) ≠ 0 := by decide
  have h21 : (2 : Fin 3) ≠ 1 := by decide
  norm_num [rivalFirst, rivalSecond, h20, h21] at a b
  have hsum : 0 < α + β := add_pos hα hβ
  linarith only [a, b, hsum]

/-- Arbitrary exact ordinal reexpression rescues both constraints while preserving the complete order. -/
theorem shared_rival_ordinal_rescue :
    (∀ i j, rivalRecodedFirst i ≤ rivalRecodedFirst j ↔ rivalFirst i ≤ rivalFirst j) ∧
      Wins ({0, 1} : Finset (Fin 3)) {2} rivalRecodedFirst rivalSecond := by
  constructor
  · intro i j
    fin_cases i <;> fin_cases j <;> norm_num [rivalFirst, rivalRecodedFirst]
  · intro a ha b hb
    have h20 : (2 : Fin 3) ≠ 0 := by decide
    have h21 : (2 : Fin 3) ≠ 1 := by decide
    rcases Finset.mem_insert.mp ha with rfl | ha
    · obtain rfl := Finset.mem_singleton.mp hb
      norm_num [rivalRecodedFirst, rivalSecond, h20, h21]
    · obtain rfl := Finset.mem_singleton.mp ha
      obtain rfl := Finset.mem_singleton.mp hb
      norm_num [rivalRecodedFirst, rivalSecond, h20, h21]

end KAM.OrdinalAttainability
