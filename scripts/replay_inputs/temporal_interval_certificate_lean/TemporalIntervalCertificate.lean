import Mathlib.Data.Finset.Basic
import Mathlib.Data.Int.Basic
import Lean.Elab.Tactic.Omega

namespace KAM.TemporalIntervalCertificate

abbrev Clock := ℕ → ℤ

def RetainedWinner (rows : Finset ℕ) (cutoff : ℤ) (clock : Clock) (winner : ℕ) : Prop :=
  winner ∈ rows ∧ clock winner ≤ cutoff ∧
    ∀ row ∈ rows, clock row ≤ cutoff → row ≤ winner

def NoEligible (rows : Finset ℕ) (cutoff : ℤ) (clock : Clock) : Prop :=
  ∀ row ∈ rows, cutoff < clock row

def InBounds (rows : Finset ℕ) (lo hi observed : Clock) : Prop :=
  ∀ row ∈ rows, lo row ≤ observed row ∧ observed row ≤ hi row

def BoundsOrdered (rows : Finset ℕ) (lo hi : Clock) : Prop :=
  ∀ row ∈ rows, lo row ≤ hi row

def CutoffBlindWinner (rows : Finset ℕ) (winner : ℕ) : Prop :=
  winner ∈ rows ∧ ∀ row ∈ rows, row ≤ winner

theorem retained_winner_unique {rows : Finset ℕ} {cutoff : ℤ} {clock : Clock} {left right : ℕ}
    (h₁ : RetainedWinner rows cutoff clock left) (h₂ : RetainedWinner rows cutoff clock right) :
    left = right :=
  Nat.le_antisymm (h₂.2.2 left h₁.1 h₁.2.1) (h₁.2.2 right h₂.1 h₂.2.1)

theorem earliest_fits {rows : Finset ℕ} {lo hi : Clock} (h : BoundsOrdered rows lo hi) :
    InBounds rows lo hi lo := by
  intro row mem
  exact ⟨le_rfl, h row mem⟩

theorem latest_fits {rows : Finset ℕ} {lo hi : Clock} (h : BoundsOrdered rows lo hi) :
    InBounds rows lo hi hi := by
  intro row mem
  exact ⟨h row mem, le_rfl⟩

theorem robust_rank_from_extrema {rows : Finset ℕ} {cutoff : ℤ} {lo hi observed : Clock} {winner : ℕ}
    (earliest : RetainedWinner rows cutoff lo winner) (latest : RetainedWinner rows cutoff hi winner)
    (fits : InBounds rows lo hi observed) :
    RetainedWinner rows cutoff observed winner := by
  refine ⟨earliest.1, le_trans (fits winner earliest.1).2 latest.2.1, ?_⟩
  intro row mem eligible
  exact earliest.2.2 row mem (le_trans (fits row mem).1 eligible)

theorem robust_rank_iff_extrema {rows : Finset ℕ} {cutoff : ℤ} {lo hi : Clock} {winner : ℕ}
    (ordered : BoundsOrdered rows lo hi) :
    (∀ observed : Clock, InBounds rows lo hi observed → RetainedWinner rows cutoff observed winner) ↔
      RetainedWinner rows cutoff lo winner ∧ RetainedWinner rows cutoff hi winner := by
  constructor
  · intro robust
    exact ⟨robust lo (earliest_fits ordered), robust hi (latest_fits ordered)⟩
  · intro extrema observed fits
    exact robust_rank_from_extrema extrema.1 extrema.2 fits

theorem pointwise_rank_certificate {rows : Finset ℕ} {cutoff : ℤ} {lo hi : Clock} {winner : ℕ}
    (ordered : BoundsOrdered rows lo hi) :
    (RetainedWinner rows cutoff lo winner ∧ RetainedWinner rows cutoff hi winner) ↔
      winner ∈ rows ∧ hi winner ≤ cutoff ∧ ∀ row ∈ rows, winner < row → cutoff < lo row := by
  constructor
  · rintro ⟨early, late⟩
    refine ⟨late.1, late.2.1, ?_⟩
    intro row mem above
    apply lt_of_not_ge
    intro eligible
    exact (not_le_of_gt above) (early.2.2 row mem eligible)
  · rintro ⟨mem, latest, ahead⟩
    have earliest : lo winner ≤ cutoff := le_trans (ordered winner mem) latest
    have maximal : ∀ row ∈ rows, lo row ≤ cutoff → row ≤ winner := by
      intro row belongs eligible
      by_contra h
      have strict : winner < row := Nat.lt_of_not_ge h
      exact (not_lt_of_ge eligible) (ahead row belongs strict)
    exact ⟨⟨mem, earliest, maximal⟩,
      ⟨mem, latest, fun row belongs eligible => maximal row belongs
        (le_trans (ordered row belongs) eligible)⟩⟩

theorem robust_absence_iff_earliest {rows : Finset ℕ} {cutoff : ℤ} {lo hi : Clock}
    (ordered : BoundsOrdered rows lo hi) :
    (∀ observed : Clock, InBounds rows lo hi observed → NoEligible rows cutoff observed) ↔
      NoEligible rows cutoff lo := by
  constructor
  · intro robust
    exact robust lo (earliest_fits ordered)
  · intro earliest observed fits row mem
    exact lt_of_lt_of_le (earliest row mem) (fits row mem).1

theorem different_extrema_forbid_robust_rank
    {rows : Finset ℕ} {cutoff : ℤ} {lo hi : Clock} {first last : ℕ}
    (ordered : BoundsOrdered rows lo hi) (early : RetainedWinner rows cutoff lo first)
    (late : RetainedWinner rows cutoff hi last) (diff : first ≠ last) :
    ¬ ∃ winner, ∀ observed : Clock, InBounds rows lo hi observed → RetainedWinner rows cutoff observed winner := by
  rintro ⟨winner, robust⟩
  have h := (robust_rank_iff_extrema ordered).mp robust
  exact diff ((retained_winner_unique early h.1).trans (retained_winner_unique h.2 late))

theorem eligibility_change_forbids_robust_rank
    {rows : Finset ℕ} {cutoff : ℤ} {lo hi : Clock} {first : ℕ}
    (ordered : BoundsOrdered rows lo hi) (early : RetainedWinner rows cutoff lo first)
    (late : NoEligible rows cutoff hi) :
    (¬ ∃ winner, ∀ observed : Clock, InBounds rows lo hi observed →
      RetainedWinner rows cutoff observed winner) ∧
      ¬ ∀ observed : Clock, InBounds rows lo hi observed → NoEligible rows cutoff observed := by
  constructor
  · rintro ⟨winner, robust⟩
    have h := robust hi (latest_fits ordered)
    exact (not_lt_of_ge h.2.1) (late winner h.1)
  · intro robust
    have h := robust lo (earliest_fits ordered)
    exact (not_lt_of_ge early.2.1) (h first early.1)

theorem tighten_preserves_robust_rank
    {rows : Finset ℕ} {cutoff : ℤ} {lo hi newLo newHi : Clock} {winner : ℕ}
    (inclusion : ∀ row ∈ rows, lo row ≤ newLo row ∧ newHi row ≤ hi row)
    (old : ∀ observed : Clock, InBounds rows lo hi observed → RetainedWinner rows cutoff observed winner) :
    ∀ observed : Clock, InBounds rows newLo newHi observed → RetainedWinner rows cutoff observed winner := by
  intro observed fits
  apply old observed
  intro row mem
  exact ⟨le_trans (inclusion row mem).1 (fits row mem).1,
    le_trans (fits row mem).2 (inclusion row mem).2⟩

theorem correlated_rank_iff_pointwise {rows : Finset ℕ} {cutoff : ℤ} {lo hi : Clock} {winner : ℕ}
    {feasible : Clock → Prop} (nonempty : ∃ observed, feasible observed)
    (fits : ∀ observed, feasible observed → InBounds rows lo hi observed)
    (lowReached : ∀ row ∈ rows, ∃ observed, feasible observed ∧ observed row = lo row)
    (highReached : ∀ row ∈ rows, ∃ observed, feasible observed ∧ observed row = hi row) :
    (∀ observed, feasible observed → RetainedWinner rows cutoff observed winner) ↔
      winner ∈ rows ∧ hi winner ≤ cutoff ∧ ∀ row ∈ rows, winner < row → cutoff < lo row := by
  constructor
  · intro stable
    obtain ⟨someClock, possible⟩ := nonempty
    have belongs := (stable someClock possible).1
    obtain ⟨upperWorld, allowed, atUpper⟩ := highReached winner belongs
    have applies := (stable upperWorld allowed).2.1
    rw [atUpper] at applies
    refine ⟨belongs, applies, ?_⟩
    intro row mem strictlyHigher
    obtain ⟨lowerWorld, allowed, atLower⟩ := lowReached row mem
    apply lt_of_not_ge
    intro eligible
    rw [← atLower] at eligible
    exact (not_le_of_gt strictlyHigher) ((stable lowerWorld allowed).2.2 row mem eligible)
  · rintro ⟨belongs, upper, excludes⟩ observed feasibleHere
    obtain ⟨someClock, possible⟩ := nonempty
    have ordered : BoundsOrdered rows lo hi :=
      fun row mem => le_trans (fits someClock possible row mem).1 (fits someClock possible row mem).2
    have extremes := (pointwise_rank_certificate ordered).mpr ⟨belongs, upper, excludes⟩
    exact robust_rank_from_extrema extremes.1 extremes.2 (fits observed feasibleHere)

def moveByOffset (civil : Clock) (offset : ℤ) : Clock := fun row => civil row - offset

theorem shared_offset_iff_extrema {rows : Finset ℕ} {cutoff minOffset maxOffset : ℤ} {civil : Clock}
    {winner : ℕ} (offsets : minOffset ≤ maxOffset) :
    (∀ shift ∈ Set.Icc minOffset maxOffset, RetainedWinner rows cutoff (moveByOffset civil shift) winner) ↔
      RetainedWinner rows cutoff (moveByOffset civil maxOffset) winner ∧
      RetainedWinner rows cutoff (moveByOffset civil minOffset) winner := by
  constructor
  · intro robust
    exact ⟨robust maxOffset ⟨offsets, le_rfl⟩, robust minOffset ⟨le_rfl, offsets⟩⟩
  · rintro ⟨early, late⟩ shift ⟨lower, upper⟩
    apply robust_rank_from_extrema early late
    intro row _
    dsimp [moveByOffset]
    omega

theorem changed_pair_forbids_one_fixed_answer {rows : Finset ℕ} {firstCutoff secondCutoff : ℤ}
    {clock : Clock} {first last : ℕ} (early : RetainedWinner rows firstCutoff clock first)
    (late : RetainedWinner rows secondCutoff clock last) (diff : first ≠ last) :
    ¬ ∃ answer, RetainedWinner rows firstCutoff clock answer ∧ RetainedWinner rows secondCutoff clock answer := by
  rintro ⟨answer, one, two⟩
  exact diff ((retained_winner_unique early one).trans (retained_winner_unique two late))

theorem winner_rank_nondecreasing {rows : Finset ℕ} {firstCutoff secondCutoff : ℤ}
    {clock : Clock} {first last : ℕ} (order : firstCutoff ≤ secondCutoff)
    (early : RetainedWinner rows firstCutoff clock first)
    (late : RetainedWinner rows secondCutoff clock last) : first ≤ last :=
  late.2.2 first early.1 (le_trans early.2.1 order)

theorem later_higher_excludes_cutoff_blind {rows : Finset ℕ} {cutoff : ℤ} {lo hi observed : Clock}
    {winner higher blind : ℕ}
    (fits : InBounds rows lo hi observed) (higherMem : higher ∈ rows) (higherRank : winner < higher)
    (future : cutoff < lo higher) (allTime : CutoffBlindWinner rows blind) :
    cutoff < observed higher ∧ blind ≠ winner := by
  refine ⟨lt_of_lt_of_le future (fits higher higherMem).1, ?_⟩
  intro eq
  have smaller := allTime.2 higher higherMem
  omega

end KAM.TemporalIntervalCertificate
