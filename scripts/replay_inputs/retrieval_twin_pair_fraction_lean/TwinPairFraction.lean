import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Fin.Embedding
import Mathlib.Logic.Equiv.Basic
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Lean.Elab.Tactic.Omega

namespace KAM.TwinPairFraction

section Ordered

variable {A B S : Type*} [Fintype A] [Fintype B] [LinearOrder S]

/-- The two disjoint exclusive sets have one opportunity per cross-pair per endpoint. -/
def pairs (A B : Type*) [Fintype A] [Fintype B] : ℕ :=
  Fintype.card A * Fintype.card B

def leftWins (s : A ⊕ B → S) (x : A × B) : Prop :=
  s (.inr x.2) < s (.inl x.1)

def rightWins (s : A ⊕ B → S) (x : A × B) : Prop :=
  s (.inl x.1) < s (.inr x.2)

def pairTies (s : A ⊕ B → S) (x : A × B) : Prop :=
  s (.inl x.1) = s (.inr x.2)

/-- Count true indicators on the complete pair roster. -/
noncomputable def count {X : Type*} [Fintype X] (p : X → Prop) : ℕ := by
  classical
  exact (Finset.univ.filter p).card

def Strict (s t : A ⊕ B → S) : Prop :=
  (∀ x, leftWins s x) ∧ (∀ x, rightWins t x)

noncomputable def wins (s t : A ⊕ B → S) : ℕ :=
  count (leftWins s) + count (rightWins t)

noncomputable def pairwiseFraction (s t : A ⊕ B → S) : ℚ :=
  (wins s t : ℚ) / (2 * pairs A B : ℕ)

noncomputable def tieFraction (s : A ⊕ B → S) : ℚ :=
  (count (pairTies s) : ℚ) / pairs A B

private theorem count_le {X : Type*} [Fintype X] (p : X → Prop) :
    count p ≤ Fintype.card X := by
  classical
  simpa [count] using Finset.card_filter_le (s := (Finset.univ : Finset X)) (p := p)

private theorem count_eq_iff {X : Type*} [Fintype X] (p : X → Prop) :
    count p = Fintype.card X ↔ ∀ x, p x := by
  classical
  constructor
  · intro h x
    have eq : Finset.univ.filter p = Finset.univ :=
      Finset.eq_of_subset_of_card_le (Finset.filter_subset _ _) (by simpa [count] using h.ge)
    exact (Finset.mem_filter.mp (by rw [eq]; exact Finset.mem_univ x)).2
  · intro h
    have all : (Finset.univ : Finset X).filter p = Finset.univ := by
      ext x
      simp [h x]
    simp only [count, all, Finset.card_univ]

theorem wins_le (s t : A ⊕ B → S) : wins s t ≤ 2 * pairs A B := by
  have h₀ := count_le (leftWins s)
  have h₁ := count_le (rightWins t)
  simp only [Fintype.card_prod] at h₀ h₁
  unfold wins pairs
  omega

/-- Strict two-ended reversal means every one of the 2pq indicators is true. -/
theorem strict_iff_all_indicators (s t : A ⊕ B → S) :
    Strict s t ↔ wins s t = 2 * pairs A B := by
  have h₀ := count_le (leftWins s)
  have h₁ := count_le (rightWins t)
  have e₀ := count_eq_iff (leftWins s)
  have e₁ := count_eq_iff (rightWins t)
  simp only [Fintype.card_prod] at h₀ h₁ e₀ e₁
  rw [Strict, ← e₀, ← e₁]
  unfold wins pairs
  omega

private theorem pairs_pos [Nonempty A] [Nonempty B] : 0 < pairs A B :=
  Nat.mul_pos Fintype.card_pos Fintype.card_pos

theorem strict_iff_pairwise_fraction_one [Nonempty A] [Nonempty B]
    (s t : A ⊕ B → S) : Strict s t ↔ pairwiseFraction s t = 1 := by
  have hp : 0 < 2 * pairs A B := Nat.mul_pos (by decide) (pairs_pos (A := A) (B := B))
  have hc : (0 : ℚ) < ((2 * pairs A B : ℕ) : ℚ) := by exact_mod_cast hp
  rw [strict_iff_all_indicators, pairwiseFraction, div_eq_iff (ne_of_gt hc), one_mul]
  exact ⟨fun h => by exact_mod_cast h, fun h => by exact_mod_cast h⟩

/-- A failed strict twin misses at least one directed comparison. -/
theorem strict_failure_count_le (s t : A ⊕ B → S) (h : ¬ Strict s t) :
    wins s t ≤ 2 * pairs A B - 1 := by
  have bound := wins_le s t
  have different : wins s t ≠ 2 * pairs A B := fun eq => h ((strict_iff_all_indicators s t).mpr eq)
  have less := lt_of_le_of_ne bound different
  omega

/-- Exact rational upper bound on the pairwise fraction for a failed strict twin. -/
theorem strict_failure_fraction_le [Nonempty A] [Nonempty B]
    (s t : A ⊕ B → S) (h : ¬ Strict s t) :
    pairwiseFraction s t ≤ 1 - 1 / ((2 * pairs A B : ℕ) : ℚ) := by
  have hp : 0 < 2 * pairs A B := Nat.mul_pos (by decide) (pairs_pos (A := A) (B := B))
  have hc : (0 : ℚ) < ((2 * pairs A B : ℕ) : ℚ) := by exact_mod_cast hp
  have integer : wins s t + 1 ≤ 2 * pairs A B := by
    have bound := strict_failure_count_le s t h
    omega
  have rational : (wins s t : ℚ) + 1 ≤ ((2 * pairs A B : ℕ) : ℚ) := by exact_mod_cast integer
  unfold pairwiseFraction
  calc
    (wins s t : ℚ) / ((2 * pairs A B : ℕ) : ℚ) ≤
        (((2 * pairs A B : ℕ) : ℚ) - 1) / ((2 * pairs A B : ℕ) : ℚ) :=
          (div_le_div_iff_of_pos_right hc).mpr (le_sub_iff_add_le.mpr rational)
    _ = 1 - 1 / ((2 * pairs A B : ℕ) : ℚ) := by
      rw [sub_div, div_self (ne_of_gt hc)]

/-- With the same score field at both endpoints, each untied pair wins exactly once. -/
theorem identical_scores_wins_and_ties (s : A ⊕ B → S) :
    wins s s + count (pairTies s) = pairs A B := by
  classical
  let u : Finset (A × B) := Finset.univ
  let l := u.filter (leftWins s)
  let r := u.filter (rightWins s)
  let t := u.filter (pairTies s)
  have hlr : Disjoint l r := by
    rw [Finset.disjoint_left]
    intro x hl hr
    exact lt_asymm (Finset.mem_filter.mp hl).2 (Finset.mem_filter.mp hr).2
  have hlt : Disjoint (l ∪ r) t := by
    rw [Finset.disjoint_left]
    intro x hor ht
    have hh := (Finset.mem_filter.mp ht).2
    unfold pairTies at hh
    rcases Finset.mem_union.mp hor with h | h
    · have win := (Finset.mem_filter.mp h).2
      unfold leftWins at win
      exact (ne_of_lt win) hh.symm
    · have win := (Finset.mem_filter.mp h).2
      unfold rightWins at win
      exact (ne_of_lt win) hh
  have hcover : l ∪ r ∪ t = u := by
    ext x
    simp only [l, r, t, u, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · intro _
      trivial
    · intro _
      rcases lt_trichotomy (s (.inl x.1)) (s (.inr x.2)) with lt | eq | gt
      · exact Or.inl (Or.inr lt)
      · exact Or.inr eq
      · exact Or.inl (Or.inl gt)
  have hcount : l.card + r.card + t.card = u.card := by
    rw [← Finset.card_union_of_disjoint hlr, ← Finset.card_union_of_disjoint hlt, hcover]
  change l.card + r.card + t.card = pairs A B
  simpa [u, pairs, Fintype.card_prod] using hcount

omit [Fintype A] [Fintype B] in
theorem identical_scores_cannot_be_strict [Nonempty A] [Nonempty B] (s : A ⊕ B → S) :
    ¬ Strict s s := by
  intro h
  obtain ⟨a⟩ := ‹Nonempty A›
  obtain ⟨b⟩ := ‹Nonempty B›
  exact lt_asymm (h.1 (a, b)) (h.2 (a, b))

/-- Query blindness places every untied pair in one win and one loss. A tie gives no wins. -/
theorem identical_scores_fraction_eq_half_untied [Nonempty A] [Nonempty B] (s : A ⊕ B → S) :
    pairwiseFraction s s = (1 - tieFraction s) / 2 := by
  have hp : (0 : ℚ) < (pairs A B : ℚ) := by
    exact_mod_cast (pairs_pos (A := A) (B := B))
  have h : (wins s s : ℚ) + (count (pairTies s) : ℚ) = (pairs A B : ℚ) := by
    exact_mod_cast identical_scores_wins_and_ties s
  rw [pairwiseFraction, tieFraction]
  push_cast
  field_simp [ne_of_gt hp]
  exact eq_sub_of_add_eq h

theorem identical_scores_tie_free_fraction_half [Nonempty A] [Nonempty B]
    (s : A ⊕ B → S) (h : count (pairTies s) = 0) :
    pairwiseFraction s s = 1 / 2 := by
  rw [identical_scores_fraction_eq_half_untied, tieFraction, h]
  simp

end Ordered

section Sharp

/-- In the first endpoint all left scores initially exceed all right scores. -/
def leftSeparated (p q : ℕ) : Fin (p + 1) ⊕ Fin (q + 1) → ℕ
  | .inl a => q + 1 + a.val
  | .inr b => b.val

/-- Only the adjacent scores at the left/right boundary are swapped. -/
def boundarySwap (p q : ℕ) : Fin (p + 1) ⊕ Fin (q + 1) → ℕ :=
  leftSeparated p q ∘ Equiv.swap (.inl 0) (.inr (Fin.last q))

def rightSeparated (p q : ℕ) : Fin (p + 1) ⊕ Fin (q + 1) → ℕ
  | .inl a => a.val
  | .inr b => p + 1 + b.val

theorem boundary_ranks_consecutive (p q : ℕ) :
    leftSeparated p q (.inl 0) = leftSeparated p q (.inr (Fin.last q)) + 1 := by
  simp [leftSeparated]

theorem boundary_swap_exactly_one_reversal (p q : ℕ) (a : Fin (p + 1)) (b : Fin (q + 1)) :
    leftWins (boundarySwap p q) (a, b) ↔ ¬ (a = 0 ∧ b = Fin.last q) := by
  have hapos : a ≠ 0 → 0 < a.val := fun ne =>
    Nat.pos_of_ne_zero (fun h => ne (Fin.val_eq_zero_iff.mp h))
  have hblt : b ≠ Fin.last q → b.val < q := by
    intro ne
    have hne : b.val ≠ q := fun h => ne (Fin.ext (by simpa using h))
    have bound := b.isLt
    omega
  by_cases ha : a = 0
  · subst a
    by_cases hb : b = Fin.last q
    · subst b
      simp [leftWins, boundarySwap, leftSeparated]
    · have h := hblt hb
      simpa [leftWins, boundarySwap, leftSeparated, Equiv.swap_apply_def, hb] using h
  · have h := hapos ha
    by_cases hb : b = Fin.last q
    · subst b
      simp [leftWins, boundarySwap, leftSeparated, Equiv.swap_apply_def, ha, Nat.lt_add_of_pos_right h]
    · have hq := hblt hb
      simp [leftWins, boundarySwap, leftSeparated, Equiv.swap_apply_def, ha, hb]
      omega

theorem right_separated_all (p q : ℕ) (x : Fin (p + 1) × Fin (q + 1)) :
    rightWins (rightSeparated p q) x := by
  have h := x.1.isLt
  simp [rightWins, rightSeparated]
  omega

private theorem count_not_one {X : Type*} [Fintype X] (x : X) :
    count (fun y => y ≠ x) = Fintype.card X - 1 := by
  classical
  calc
    count (fun y => y ≠ x) = ((Finset.univ : Finset X).erase x).card := by
      unfold count
      congr 1
      ext y
      simp
    _ = Fintype.card X - 1 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ x), Finset.card_univ]

/-- At every positive rectangular pair arity there is exactly one failed directed comparison. -/
theorem adjacent_swap_sharp_count (p q : ℕ) :
    ¬ Strict (boundarySwap p q) (rightSeparated p q) ∧
    wins (boundarySwap p q) (rightSeparated p q) =
      2 * pairs (Fin (p + 1)) (Fin (q + 1)) - 1 := by
  constructor
  · intro H
    exact ((boundary_swap_exactly_one_reversal p q 0 (Fin.last q)).mp (H.1 (0, Fin.last q))) ⟨rfl, rfl⟩
  · have h : leftWins (boundarySwap p q) =
        (fun y => y ≠ ((0 : Fin (p + 1)), Fin.last q)) := by
      funext y
      rcases y with ⟨a, b⟩
      apply propext
      rw [boundary_swap_exactly_one_reversal]
      simp
    have right := (count_eq_iff (rightWins (rightSeparated p q))).mpr (right_separated_all p q)
    rw [wins, h, count_not_one, right, Fintype.card_prod]
    have positive := pairs_pos (A := Fin (p + 1)) (B := Fin (q + 1))
    unfold pairs at *
    omega

/-- The rational failed-twin upper bound is attained by a single boundary swap. -/
theorem adjacent_swap_achieves_fraction_bound (p q : ℕ) :
    pairwiseFraction (boundarySwap p q) (rightSeparated p q) =
      1 - 1 / ((2 * pairs (Fin (p + 1)) (Fin (q + 1)) : ℕ) : ℚ) := by
  let N := 2 * pairs (Fin (p + 1)) (Fin (q + 1))
  have hN : 0 < N := Nat.mul_pos (by decide) (pairs_pos (A := Fin (p + 1)) (B := Fin (q + 1)))
  have hN₀ : (N : ℚ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
  have h1 : 1 ≤ N := hN
  rw [pairwiseFraction, (adjacent_swap_sharp_count p q).2]
  change ((N - 1 : ℕ) : ℚ) / (N : ℚ) = 1 - 1 / (N : ℚ)
  rw [Nat.cast_sub h1, Nat.cast_one, sub_div, div_self hN₀]

end Sharp


section UniformInterleaving

/-- Positions occupied by the designated cohort within an interleaving of p and q rows. -/
def interleavings (p q : ℕ) : Finset (Finset (Fin (p + q))) :=
  (Finset.univ : Finset (Fin (p + q))).powersetCard p

def frontSlots (p q : ℕ) : Finset (Fin (p + q)) :=
  Finset.univ.map (Fin.castLEEmb (Nat.le_add_right p q))

theorem interleavings_card (p q : ℕ) :
    (interleavings p q).card = Nat.choose (p + q) p := by
  simp [interleavings, Finset.card_powersetCard]

theorem frontSlots_card (p q : ℕ) : (frontSlots p q).card = p := by
  simp [frontSlots]

theorem mem_frontSlots (p q : ℕ) (i : Fin (p + q)) :
    i ∈ frontSlots p q ↔ i.val < p := by
  simp only [frontSlots, Finset.mem_map, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨j, h⟩
    have eq : j.val = i.val := congrArg Fin.val h
    rw [← eq]
    exact j.isLt
  · intro h
    exact ⟨⟨i.val, h⟩, Fin.ext rfl⟩

def SlotsStrict {n : ℕ} (s : Finset (Fin n)) : Prop :=
  ∀ a ∈ s, ∀ b ∉ s, a < b

/-- All cross-pairs have the desired order iff the designated cohort takes the prefix. -/
theorem slotwise_strict_iff_front (p q : ℕ) (s : Finset (Fin (p + q))) (hs : s.card = p) :
    SlotsStrict s ↔ s = frontSlots p q := by
  have hc : s.card = (frontSlots p q).card := hs.trans (frontSlots_card p q).symm
  constructor
  · intro strict
    apply Finset.eq_of_subset_of_card_le _ hc.ge
    intro a ha
    by_contra hn
    have hlarge : p ≤ a.val := le_of_not_gt fun hl => hn ((mem_frontSlots p q a).mpr hl)
    have incl : frontSlots p q ⊆ s := by
      intro b hb
      by_contra hnb
      have hsmall := (mem_frontSlots p q b).mp hb
      have order : a.val < b.val := strict a ha b hnb
      omega
    have eq := Finset.eq_of_subset_of_card_le incl hc.le
    exact hn (eq.symm ▸ ha)
  · rintro rfl a ha b hb
    have hsmall := (mem_frontSlots p q a).mp ha
    have hlarge : p ≤ b.val := le_of_not_gt fun hl => hb ((mem_frontSlots p q b).mpr hl)
    change a.val < b.val
    exact lt_of_lt_of_le hsmall hlarge

theorem front_mem_interleavings (p q : ℕ) : frontSlots p q ∈ interleavings p q := by
  apply Finset.mem_powersetCard.mpr
  exact ⟨Finset.subset_univ _, frontSlots_card p q⟩

/-- Separate position slots are drawn at the two endpoints, for the endpoint's own cohort. -/
def twoEndpointSpace (p q : ℕ) :
    Finset (Finset (Fin (p + q)) × Finset (Fin (q + p))) :=
  (interleavings p q) ×ˢ (interleavings q p)

noncomputable def strictSlotSamples (p q : ℕ) :
    Finset (Finset (Fin (p + q)) × Finset (Fin (q + p))) := by
  classical
  exact (twoEndpointSpace p q).filter fun z => SlotsStrict z.1 ∧ SlotsStrict z.2

theorem two_endpoint_space_card (p q : ℕ) :
    (twoEndpointSpace p q).card = (Nat.choose (p + q) p) ^ 2 := by
  rw [twoEndpointSpace, Finset.card_product, interleavings_card, interleavings_card,
    Nat.add_comm q p, ← Nat.choose_symm_add (a := p) (b := q), pow_two]

theorem strict_slot_sample_unique (p q : ℕ) :
    strictSlotSamples p q = {(frontSlots p q, frontSlots q p)} := by
  classical
  ext z
  rw [strictSlotSamples, Finset.mem_filter, twoEndpointSpace, Finset.mem_product, Finset.mem_singleton]
  constructor
  · rintro ⟨⟨hp, hq⟩, ha, hb⟩
    have sp := (Finset.mem_powersetCard.mp hp).2
    have sq := (Finset.mem_powersetCard.mp hq).2
    exact Prod.ext ((slotwise_strict_iff_front p q z.1 sp).mp ha)
      ((slotwise_strict_iff_front q p z.2 sq).mp hb)
  · rintro rfl
    exact ⟨⟨front_mem_interleavings p q, front_mem_interleavings q p⟩,
      (slotwise_strict_iff_front p q _ (frontSlots_card p q)).2 rfl,
      (slotwise_strict_iff_front q p _ (frontSlots_card q p)).2 rfl⟩

/-- Exact uniform probability for independent uniformly drawn endpoint slot interleavings. -/
theorem uniform_independent_interleaving_strict_probability (p q : ℕ) :
    ((strictSlotSamples p q).card : ℚ) / (twoEndpointSpace p q).card =
      1 / ((Nat.choose (p + q) p : ℚ) ^ 2) := by
  rw [strict_slot_sample_unique, Finset.card_singleton, two_endpoint_space_card]
  push_cast
  norm_num

/-- The familiar labeled-order factorial ratio reduces to the same binomial reciprocal. -/
theorem labeled_factorial_ratio_eq_interleaving_ratio (p q : ℕ) :
    ((p.factorial : ℚ) * (q.factorial : ℚ)) / ((p + q).factorial : ℚ) =
      1 / ((p + q).choose p : ℚ) := by
  have algebra : (p + q).choose p * p.factorial * q.factorial = (p + q).factorial := by
    have h := Nat.choose_mul_factorial_mul_factorial (Nat.le_add_right p q)
    rw [show p + q - p = q by omega] at h
    exact h
  have lifted : ((p + q).choose p : ℚ) * (p.factorial : ℚ) * (q.factorial : ℚ) =
      ((p + q).factorial : ℚ) := by exact_mod_cast algebra
  have hc : ((p + q).choose p : ℚ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt (Nat.choose_pos (Nat.le_add_right p q)))
  have hp : (p.factorial : ℚ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt (Nat.factorial_pos p))
  have hq : (q.factorial : ℚ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt (Nat.factorial_pos q))
  rw [← lifted]
  field_simp [hc, hp, hq]

end UniformInterleaving

end KAM.TwinPairFraction
