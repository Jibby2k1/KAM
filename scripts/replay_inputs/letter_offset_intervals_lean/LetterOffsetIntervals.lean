import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Max
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Linarith

/-! Exact mirrored binary decisions with a shared displayed-letter offset. -/

namespace KAM.LetterOffsetIntervals

/-- The original first option is displayed A in the native view. -/
def nativeFirst (d offset : ℝ) : Prop := offset ≤ d

/-- In the reversed view, the original first option is displayed B.
Displayed A wins an exact tie in both views. -/
def mirrorFirst (d offset : ℝ) : Prop := d < offset

def pooledFirst (d₀ d₁ : ℝ) : Prop := d₁ ≤ d₀

def canonicalAgreement (d₀ d₁ offset : ℝ) : Prop :=
  (nativeFirst d₀ offset ↔ pooledFirst d₀ d₁) ∧
    (mirrorFirst d₁ offset ↔ pooledFirst d₀ d₁)

def strictAgreement (d₀ d₁ offset : ℝ) : Prop :=
  ((pooledFirst d₀ d₁ ∧ offset < d₀) ∨ (¬ pooledFirst d₀ d₁ ∧ d₀ < offset)) ∧
  ((pooledFirst d₀ d₁ ∧ d₁ < offset) ∨ (¬ pooledFirst d₀ d₁ ∧ offset < d₁))

def canonicalGold (d₀ d₁ offset : ℝ) (goldFirst : Prop) : Prop :=
  (nativeFirst d₀ offset ↔ goldFirst) ∧ (mirrorFirst d₁ offset ↔ goldFirst)

/-- Lower endpoint excluded, upper endpoint included. Equal original gaps
give an empty interval under the canonical displayed-A rule. -/
theorem canonical_iff_half_open (d₀ d₁ offset : ℝ) :
    canonicalAgreement d₀ d₁ offset ↔ min d₀ d₁ < offset ∧ offset ≤ max d₀ d₁ := by
  rcases lt_trichotomy d₀ d₁ with lt | eq | gt
  · simp [canonicalAgreement, nativeFirst, mirrorFirst, pooledFirst, not_le.mpr lt,
      min_eq_left lt.le, max_eq_right lt.le, not_le, not_lt]
  · subst d₁
    simp [canonicalAgreement, nativeFirst, mirrorFirst, pooledFirst, and_comm]
  · simp [canonicalAgreement, nativeFirst, mirrorFirst, pooledFirst, gt.le, and_comm]

/-- Requiring strict wins in both physical views excludes both endpoints. -/
theorem strict_iff_open (d₀ d₁ offset : ℝ) :
    strictAgreement d₀ d₁ offset ↔ min d₀ d₁ < offset ∧ offset < max d₀ d₁ := by
  rcases lt_trichotomy d₀ d₁ with lt | eq | gt
  · simp [strictAgreement, pooledFirst, not_le.mpr lt, min_eq_left lt.le, max_eq_right lt.le]
  · subst d₁
    simp [strictAgreement, pooledFirst, and_comm]
  · simp [strictAgreement, pooledFirst, gt.le, and_comm]

theorem canonical_gold_iff_pooled_gold_and_interval (d₀ d₁ offset : ℝ) (goldFirst : Prop) :
    canonicalGold d₀ d₁ offset goldFirst ↔
      (pooledFirst d₀ d₁ ↔ goldFirst) ∧ min d₀ d₁ < offset ∧ offset ≤ max d₀ d₁ := by
  rw [← canonical_iff_half_open]
  constructor
  · intro both
    have poolGold : pooledFirst d₀ d₁ ↔ goldFirst := by
      constructor
      · intro pool
        by_contra notGold
        have notNative : ¬ nativeFirst d₀ offset := fun h => notGold (both.1.mp h)
        have notMirror : ¬ mirrorFirst d₁ offset := fun h => notGold (both.2.mp h)
        have lower : d₀ < offset := not_le.mp notNative
        have upper : offset ≤ d₁ := not_lt.mp notMirror
        exact (not_lt_of_ge pool) (lower.trans_le upper)
      · intro gold
        have native : offset ≤ d₀ := both.1.mpr gold
        have mirror : d₁ < offset := both.2.mpr gold
        exact mirror.le.trans native
    exact ⟨poolGold, both.1.trans poolGold.symm, both.2.trans poolGold.symm⟩
  · rintro ⟨poolGold, native, mirror⟩
    exact ⟨native.trans poolGold, mirror.trans poolGold⟩

theorem no_canonical_agreement_at_lower (d₀ d₁ : ℝ) :
    ¬ canonicalAgreement d₀ d₁ (min d₀ d₁) := by
  simp [canonical_iff_half_open]

theorem upper_endpoint_iff_distinct (d₀ d₁ : ℝ) :
    canonicalAgreement d₀ d₁ (max d₀ d₁) ↔ d₀ ≠ d₁ := by
  rw [canonical_iff_half_open]
  rcases lt_trichotomy d₀ d₁ with lt | eq | gt
  · simp [min_eq_left lt.le, max_eq_right lt.le, lt, lt.ne]
  · simp [eq]
  · simp [min_eq_right gt.le, max_eq_left gt.le, gt, gt.ne']

/-- The per-row center attains strict agreement whenever agreement is possible. -/
theorem strict_midpoint_iff_distinct (d₀ d₁ : ℝ) :
    strictAgreement d₀ d₁ ((d₀ + d₁) / 2) ↔ d₀ ≠ d₁ := by
  rw [strict_iff_open]
  rcases lt_trichotomy d₀ d₁ with lt | eq | gt
  · rw [min_eq_left lt.le, max_eq_right lt.le]
    exact ⟨fun _ => lt.ne, fun _ => ⟨by linarith, by linarith⟩⟩
  · subst d₁
    simp only [min_self, max_self, ne_eq, not_true_eq_false, iff_false]
    rintro ⟨lo, hi⟩
    exact (lt_irrefl _) (lo.trans hi)
  · rw [min_eq_right gt.le, max_eq_left gt.le]
    exact ⟨fun _ => gt.ne', fun _ => ⟨by linarith, by linarith⟩⟩

/-- The per-row midpoint is canonical-successful exactly for non-tied pooled
gaps under the displayed-A tie convention. -/
theorem canonical_midpoint_iff_distinct (d₀ d₁ : ℝ) :
    canonicalAgreement d₀ d₁ ((d₀ + d₁) / 2) ↔ d₀ ≠ d₁ := by
  constructor
  · intro accepted equal
    subst d₁
    have inside := (canonical_iff_half_open d₀ d₀ ((d₀ + d₀) / 2)).mp accepted
    have impossible : d₀ < d₀ := by linarith [inside.1, min_self d₀]
    exact (lt_irrefl _) impossible
  · intro distinct
    have strict := (strict_midpoint_iff_distinct d₀ d₁).mpr distinct
    have inside := (strict_iff_open d₀ d₁ ((d₀ + d₁) / 2)).mp strict
    exact (canonical_iff_half_open d₀ d₁ _).mpr ⟨inside.1, inside.2.le⟩

theorem midpoint_gold_iff_pooled_gold_and_distinct (d₀ d₁ : ℝ) (goldFirst : Prop) :
    canonicalGold d₀ d₁ ((d₀ + d₁) / 2) goldFirst ↔
      (pooledFirst d₀ d₁ ↔ goldFirst) ∧ d₀ ≠ d₁ := by
  rw [canonical_gold_iff_pooled_gold_and_interval, ← canonical_iff_half_open, canonical_midpoint_iff_distinct]

noncomputable def active {ι : Type*} (panel : Finset ι) (left right : ι → ℝ) (point : ℝ) :
    Finset ι := by
  classical
  exact panel.filter fun i => left i < point ∧ point ≤ right i

theorem mem_active {ι : Type*} (panel : Finset ι) (left right : ι → ℝ) (point : ℝ) (i : ι) :
    i ∈ active panel left right point ↔ i ∈ panel ∧ left i < point ∧ point ≤ right i := by
  classical
  simp [active]

/-- Move right to the nearest right endpoint among the currently active rows.
Every active row survives because the right endpoint is included. -/
theorem active_rows_survive_to_observed_right {ι : Type*} (panel : Finset ι)
    (left right : ι → ℝ) (point : ℝ) (live : (active panel left right point).Nonempty) :
    ∃ i ∈ active panel left right point, point ≤ right i ∧
      active panel left right point ⊆ active panel left right (right i) := by
  classical
  obtain ⟨i, inActive, least⟩ := Finset.exists_min_image (active panel left right point) right live
  have reached := ((mem_active panel left right point i).mp inActive).2.2
  refine ⟨i, inActive, reached, ?_⟩
  intro j hj
  obtain ⟨inPanel, below, _⟩ := (mem_active panel left right point j).mp hj
  exact (mem_active panel left right (right i) j).mpr
    ⟨inPanel, below.trans_le reached, least j hj⟩

/-- For a nonempty panel even an all-empty interval family has a right
endpoint attaining its maximum coverage (zero). -/
theorem observed_right_endpoint_dominates {ι : Type*} (panel : Finset ι)
    (left right : ι → ℝ) (rows : panel.Nonempty) (point : ℝ) :
    ∃ i ∈ panel, active panel left right point ⊆ active panel left right (right i) := by
  classical
  by_cases live : (active panel left right point).Nonempty
  · obtain ⟨i, activeRow, _, preserved⟩ := active_rows_survive_to_observed_right panel left right point live
    exact ⟨i, ((mem_active panel left right point i).mp activeRow).1, preserved⟩
  · obtain ⟨i, member⟩ := rows
    exact ⟨i, member, fun j hj => (live ⟨j, hj⟩).elim⟩

/-- The optimum exists at an observed right endpoint. The panel may already
have been filtered to exactly the pooled-correct rows. -/
theorem observed_right_endpoint_attains_maximum {ι : Type*} (panel : Finset ι)
    (left right : ι → ℝ) (rows : panel.Nonempty) :
    ∃ i ∈ panel, ∀ point : ℝ,
      (active panel left right point).card ≤ (active panel left right (right i)).card := by
  classical
  obtain ⟨i, member, largest⟩ := Finset.exists_max_image panel
    (fun j => (active panel left right (right j)).card) rows
  refine ⟨i, member, ?_⟩
  intro point
  obtain ⟨j, inPanel, preserved⟩ := observed_right_endpoint_dominates panel left right rows point
  exact (Finset.card_le_card preserved).trans (largest j inPanel)

theorem empty_panel_coverage {ι : Type*} (left right : ι → ℝ) (point : ℝ) :
    (active ∅ left right point).card = 0 := by
  classical
  simp [active]

/-- Every interval is satisfied exactly on the intersection with the same
strict lower side and inclusive upper side. -/
theorem all_rows_iff_extrema {ι : Type*} (panel : Finset ι) (left right : ι → ℝ)
    (rows : panel.Nonempty) (point : ℝ) :
    (∀ i ∈ panel, left i < point ∧ point ≤ right i) ↔
      (panel.image left).max' (rows.image left) < point ∧
        point ≤ (panel.image right).min' (rows.image right) := by
  classical
  constructor
  · intro all
    obtain ⟨lo, hlo, elo⟩ := Finset.mem_image.mp (Finset.max'_mem (panel.image left) (rows.image left))
    obtain ⟨hi, hhi, ehi⟩ := Finset.mem_image.mp (Finset.min'_mem (panel.image right) (rows.image right))
    exact ⟨elo ▸ (all lo hlo).1, ehi ▸ (all hi hhi).2⟩
  · intro h i hi
    have l := Finset.le_max' (panel.image left) (left i) (Finset.mem_image_of_mem left hi)
    have r := Finset.min'_le (panel.image right) (right i) (Finset.mem_image_of_mem right hi)
    exact ⟨l.trans_lt h.1, h.2.trans r⟩

theorem common_offset_iff_separated_extrema {ι : Type*} (panel : Finset ι)
    (left right : ι → ℝ) (rows : panel.Nonempty) :
    (∃ point : ℝ, ∀ i ∈ panel, left i < point ∧ point ≤ right i) ↔
      (panel.image left).max' (rows.image left) < (panel.image right).min' (rows.image right) := by
  constructor
  · rintro ⟨point, all⟩
    have ends := (all_rows_iff_extrema panel left right rows point).mp all
    exact ends.1.trans_le ends.2
  · intro h
    refine ⟨_, (all_rows_iff_extrema panel left right rows _).mpr ⟨h, le_rfl⟩⟩

/-- Across consecutive endpoint events, a proper interval remains active unless
it ends now, and a new interval only activates just after its lower endpoint. -/
theorem interval_between_events {lower upper current next : ℝ} (proper : lower < upper)
    (ordered : current < next)
    (noLower : ¬ (current < lower ∧ lower < next))
    (noUpper : ¬ (current < upper ∧ upper < next)) :
    (lower < next ∧ next ≤ upper) ↔
      ((lower < current ∧ current ≤ upper) ∧ upper ≠ current) ∨ lower = current := by
  constructor
  · intro thenActive
    rcases lt_trichotomy lower current with h | h | h
    · exact Or.inl ⟨⟨h, ordered.le.trans thenActive.2⟩,
        ne_of_gt (ordered.trans_le thenActive.2)⟩
    · exact Or.inr h
    · exact (noLower ⟨h, thenActive.1⟩).elim
  · rintro (⟨nowActive, remains⟩ | begins)
    · have prior : current < upper := lt_of_le_of_ne nowActive.2 (Ne.symm remains)
      exact ⟨nowActive.1.trans ordered, le_of_not_gt (fun middle => noUpper ⟨prior, middle⟩)⟩
    · have prior : current < upper := begins ▸ proper
      exact ⟨begins.symm ▸ ordered, le_of_not_gt (fun middle => noUpper ⟨prior, middle⟩)⟩

/-- Exact sweep recurrence using the pre-update count at the endpoint.
Intervals ending now are counted now and removed for the next endpoint. -/
theorem event_count_update {ι : Type*} (panel : Finset ι) (left right : ι → ℝ)
    (current next : ℝ)
    (proper : ∀ i ∈ panel, left i < right i) (ordered : current < next)
    (noLower : ∀ i ∈ panel, ¬ (current < left i ∧ left i < next))
    (noUpper : ∀ i ∈ panel, ¬ (current < right i ∧ right i < next)) : by
    classical
    exact
      let ends := panel.filter (fun i => right i = current)
      let starts := panel.filter (fun i => left i = current)
      (active panel left right next).card + ends.card =
        (active panel left right current).card + starts.card
    := by
  classical
  dsimp only
  let ends := panel.filter (fun i => right i = current)
  let starts := panel.filter (fun i => left i = current)
  let nowActive := active panel left right current
  let carried := nowActive \ ends
  have subset : ends ⊆ nowActive := by
    intro i h
    obtain ⟨member, atEnd⟩ := Finset.mem_filter.mp h
    exact (mem_active panel left right current i).mpr
      ⟨member, atEnd ▸ proper i member, atEnd.ge⟩
  have separated : Disjoint carried starts := by
    apply Finset.disjoint_left.mpr
    intro i older later
    have still := (mem_active panel left right current i).mp (Finset.mem_sdiff.mp older).1
    exact (ne_of_lt still.2.1) (Finset.mem_filter.mp later).2
  have next_eq : active panel left right next = carried ∪ starts := by
    ext i
    simp only [mem_active, Finset.mem_union, carried, Finset.mem_sdiff, nowActive,
      ends, starts, Finset.mem_filter]
    constructor
    · rintro ⟨member, later⟩
      rcases (interval_between_events (proper i member) ordered
        (noLower i member) (noUpper i member)).mp later with ⟨earlier, carry⟩ | begins
      · exact Or.inl ⟨⟨member, earlier⟩, fun atEnd => carry atEnd.2⟩
      · exact Or.inr ⟨member, begins⟩
    · rintro (⟨⟨member, Earlier⟩, noEnd⟩ | ⟨member, begins⟩)
      · exact ⟨member, (interval_between_events (proper i member) ordered
          (noLower i member) (noUpper i member)).mpr (Or.inl ⟨Earlier, fun e => noEnd ⟨member, e⟩⟩)⟩
      · exact ⟨member, (interval_between_events (proper i member) ordered
          (noLower i member) (noUpper i member)).mpr (Or.inr begins)⟩
  change (active panel left right next).card + ends.card = nowActive.card + starts.card
  rw [next_eq, Finset.card_union_of_disjoint separated]
  have counts : carried.card + ends.card = nowActive.card := Finset.card_sdiff_add_card_eq_card subset
  rw [← counts]
  ac_rfl

/-- A closed uncertainty range is contained in the feasible interval exactly
when both of its endpoints respect the tie policy. -/
theorem robust_offset_range (lower upper first last : ℝ) (ordered : first ≤ last) :
    (∀ offset : ℝ, first ≤ offset → offset ≤ last → lower < offset ∧ offset ≤ upper) ↔
      lower < first ∧ last ≤ upper := by
  constructor
  · intro every
    exact ⟨(every first le_rfl ordered).1, (every last ordered le_rfl).2⟩
  · intro h offset after before
    exact ⟨h.1.trans_le after, before.trans h.2⟩

theorem robust_radius_iff_eroded_interval (lower upper center radius : ℝ) (nonneg : 0 ≤ radius) :
    (∀ shift : ℝ, |shift| ≤ radius → lower < center + shift ∧ center + shift ≤ upper) ↔
      lower + radius < center ∧ center ≤ upper - radius := by
  constructor
  · intro guard
    have down := guard (-radius) (by simp [abs_neg, abs_of_nonneg nonneg])
    have up := guard radius (by simp [abs_of_nonneg nonneg])
    exact ⟨by linarith [down.1], by linarith [up.2]⟩
  · intro ends shift bounded
    obtain ⟨a, b⟩ := abs_le.mp bounded
    exact ⟨by linarith [ends.1], by linarith [ends.2]⟩

end KAM.LetterOffsetIntervals
