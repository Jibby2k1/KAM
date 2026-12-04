import Init

/-! Exact Boolean-grid statements with explicitly restricted observations. -/

namespace KAM.NaturalCheckerboard

abbrev Grid := Bool → Bool → Bool

/-- The common alternating relation, parameterized by its unknown origin payload. -/
def checker (origin station date : Bool) : Bool :=
  if station = date then origin else !origin

def Alternates (grid : Grid) : Prop :=
  (∀ station, grid station true = !(grid station false)) ∧
  (∀ date, grid true date = !(grid false date))

private def hit (prediction answer : Bool) : Nat :=
  if prediction = answer then 1 else 0

/-- Every station-date cell contributes once to the count. -/
def correctCount (prediction answer : Grid) : Nat :=
  hit (prediction false false) (answer false false) +
  hit (prediction false true) (answer false true) +
  hit (prediction true false) (answer true false) +
  hit (prediction true true) (answer true true)

theorem checker_alternates (origin : Bool) : Alternates (checker origin) := by
  constructor
  · intro station
    cases origin <;> cases station <;> decide
  · intro date
    cases origin <;> cases date <;> decide

theorem alternating_form (grid : Grid) (pattern : Alternates grid) (station date : Bool) :
    grid station date = checker (grid false false) station date := by
  cases station <;> cases date
  · rfl
  · simpa only [checker, Bool.false_eq_true, if_false] using pattern.1 false
  · simpa only [checker, Bool.true_eq_false, if_false] using pattern.2 false
  · rw [pattern.1 true, pattern.2 false]
    cases grid false false <;> decide

theorem station_only_exactly_two (grid : Grid) (pattern : Alternates grid) (stationOnly : Bool → Bool) :
    correctCount (fun station _ => stationOnly station) grid = 2 := by
  simp only [correctCount, pattern.1 false, pattern.1 true, pattern.2 false]
  cases stationOnly false <;> cases stationOnly true <;> cases grid false false <;> decide

theorem date_only_exactly_two (grid : Grid) (pattern : Alternates grid) (dateOnly : Bool → Bool) :
    correctCount (fun _ date => dateOnly date) grid = 2 := by
  simp only [correctCount, pattern.1 false, pattern.1 true, pattern.2 false]
  cases dateOnly false <;> cases dateOnly true <;> cases grid false false <;> decide

/-- Decode all answer categories from one labeled coordinate and the public alternating relation. -/
def reconstruct (observedStation observedDate payload station date : Bool) : Bool :=
  if (station = date) ↔ (observedStation = observedDate) then payload else !payload

private theorem reconstruct_checker (origin observedStation observedDate station date : Bool) :
    reconstruct observedStation observedDate (checker origin observedStation observedDate) station date =
      checker origin station date := by
  cases origin <;> cases observedStation <;> cases observedDate <;> cases station <;> cases date <;> decide

theorem any_observed_payload_reconstructs (grid : Grid) (pattern : Alternates grid)
    (observedStation observedDate station date : Bool) :
    reconstruct observedStation observedDate (grid observedStation observedDate) station date =
      grid station date := by
  rw [alternating_form grid pattern observedStation observedDate, alternating_form grid pattern station date]
  exact reconstruct_checker _ _ _ _ _

theorem one_payload_uniquely_determines (left right : Grid) (leftPattern : Alternates left)
    (rightPattern : Alternates right) (observedStation observedDate : Bool)
    (agrees : left observedStation observedDate = right observedStation observedDate) (station date : Bool) :
    left station date = right station date := by
  rw [← any_observed_payload_reconstructs left leftPattern observedStation observedDate station date,
      ← any_observed_payload_reconstructs right rightPattern observedStation observedDate station date, agrees]

/-- The metadata and the requested coordinates are supplied identically for every grid completion. -/
def noPayloadObservation {α : Type} (metadata : α) (station date : Bool) (_grid : Grid) : α × Bool × Bool :=
  (metadata, station, date)

theorem no_payload_has_two_opposite_completions {α : Type} (metadata : α) (station date : Bool) :
    ∃ left right : Grid, Alternates left ∧ Alternates right ∧
      noPayloadObservation metadata station date left = noPayloadObservation metadata station date right ∧
      (∀ s d, right s d = !(left s d)) ∧ left station date ≠ right station date := by
  refine ⟨checker false, checker true, checker_alternates false, checker_alternates true, rfl, ?_, ?_⟩
  · intro s d
    cases s <;> cases d <;> decide
  · cases station <;> cases date <;> decide

end KAM.NaturalCheckerboard

#print axioms KAM.NaturalCheckerboard.checker_alternates
#print axioms KAM.NaturalCheckerboard.alternating_form
#print axioms KAM.NaturalCheckerboard.station_only_exactly_two
#print axioms KAM.NaturalCheckerboard.date_only_exactly_two
#print axioms KAM.NaturalCheckerboard.any_observed_payload_reconstructs
#print axioms KAM.NaturalCheckerboard.one_payload_uniquely_determines
#print axioms KAM.NaturalCheckerboard.no_payload_has_two_opposite_completions
