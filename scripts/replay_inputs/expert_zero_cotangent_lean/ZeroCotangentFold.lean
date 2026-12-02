import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Int.Basic
import Mathlib.Tactic.NormNum

namespace KAM.ZeroCotangentFold

/-- A left fold keeps any domain closed under its transition. -/
theorem foldl_preserves {S E : Type*} (advance : S → E → S) (domain : S → Prop)
    (closed : ∀ s e, domain s → domain (advance s e))
    (rows : List E) (start : S) (inside : domain start) :
    domain (rows.foldl advance start) := by
  induction rows generalizing start with
  | nil => exact inside
  | cons row rest ih => exact ih _ (closed start row inside)

/-- Filtering inert events in their original order preserves the whole accumulator. -/
theorem foldl_filter_eq_of_invariant {S E : Type*} (advance : S → E → S)
    (domain : S → Prop) (keep : E → Bool)
    (closed : ∀ s e, domain s → domain (advance s e))
    (inert : ∀ s e, domain s → keep e = false → advance s e = s)
    (rows : List E) (start : S) (inside : domain start) :
    (rows.filter keep).foldl advance start = rows.foldl advance start := by
  induction rows generalizing start with
  | nil => rfl
  | cons row rest ih =>
      cases test : keep row with
      | false =>
          simpa [List.filter_cons, test, List.foldl_cons, inert start row inside test] using
            ih start inside
      | true =>
          simpa [List.filter_cons, test, List.foldl_cons] using
            ih (advance start row) (closed start row inside)

/-- A positional map of events preserves a fold when its transition agrees on the domain. -/
theorem foldl_map_eq_of_invariant {S E : Type*} (advance : S → E → S)
    (domain : S → Prop) (replace : E → E)
    (closed : ∀ s e, domain s → domain (advance s e))
    (agrees : ∀ s e, domain s → advance s (replace e) = advance s e)
    (rows : List E) (start : S) (inside : domain start) :
    (rows.map replace).foldl advance start = rows.foldl advance start := by
  induction rows generalizing start with
  | nil => rfl
  | cons row rest ih =>
      simpa only [List.map_cons, List.foldl_cons, agrees start row inside] using
        ih (advance start row) (closed start row inside)

/--
An integer-coordinate signed finite word. In the binary32 interpretation, one
coordinate unit is one minimum positive subnormal. Representability is separate.
-/
inductive Word where
  | posZero
  | negZero
  | nonzero (coordinate : ℤ) (notZero : coordinate ≠ 0)
  deriving DecidableEq

def Word.units : Word → ℤ
  | .posZero | .negZero => 0
  | .nonzero coordinate _ => coordinate

def Word.ofUnits (n : ℤ) : Word :=
  if h : n = 0 then .posZero else .nonzero n h

/-- Zero magnitude recognizes precisely the two signed zero words. -/
theorem units_eq_zero_iff (word : Word) :
    word.units = 0 ↔ word = .posZero ∨ word = .negZero := by
  cases word with
  | posZero | negZero => simp [Word.units]
  | nonzero n hn => simp [Word.units, hn]

/-- The canonical constructor preserves the integer coordinate. -/
theorem units_ofUnits (n : ℤ) : (Word.ofUnits n).units = n := by
  by_cases h : n = 0 <;> simp [Word.ofUnits, Word.units, h]

/-- The canonical constructor always uses positive zero. -/
theorem ofUnits_ne_negZero (n : ℤ) : Word.ofUnits n ≠ .negZero := by
  by_cases h : n = 0 <;> simp [Word.ofUnits, h]

/-- The pointwise bit-level domain excludes negative zero but admits nonzero words. -/
theorem ofUnits_units_of_ne_negZero (a : Word) (ha : a ≠ .negZero) :
    Word.ofUnits a.units = a := by
  cases a with
  | posZero => simp [Word.ofUnits, Word.units]
  | negZero => exact (ha rfl).elim
  | nonzero n hn => simp [Word.ofUnits, Word.units, hn]

/-- A successful abstract finite rounding chooses a nearest representable integer. -/
def Nearest (representable : ℤ → Prop) (exact chosen : ℤ) : Prop :=
  representable chosen ∧
    ∀ neighbor, representable neighbor → |exact - chosen| ≤ |exact - neighbor|

/-- Exact representable coordinates succeed. Overflow may be reported as failure. -/
structure RoundSpec (representable : ℤ → Prop) (round : ℤ → Option ℤ) : Prop where
  exact {n : ℤ} : representable n → round n = some n
  nearest {n r : ℤ} : round n = some r → Nearest representable n r

/-- With gradual underflow, a nonzero integral sum has a closer candidate than zero. -/
theorem nearest_nonzero_of_exact_nonzero {representable : ℤ → Prop} (up : representable 1)
    (down : representable (-1)) {exact chosen : ℤ} (nearest : Nearest representable exact chosen)
    (nonzero : exact ≠ 0) : chosen ≠ 0 := by
  intro hz
  rcases lt_or_gt_of_ne nonzero with h | h
  · have closer := nearest.2 (-1) down
    have side : exact - (-1 : ℤ) ≤ 0 := by omega
    rw [hz, sub_zero, abs_of_neg h, abs_of_nonpos side] at closer
    omega
  · have closer := nearest.2 1 up
    have side : 0 ≤ exact - (1 : ℤ) := by omega
    rw [hz, sub_zero, abs_of_pos h, abs_of_nonneg side] at closer
    omega

/-- Successful finite rounding has zero magnitude exactly at exact zero. -/
theorem successful_round_zero_iff {representable : ℤ → Prop} {round : ℤ → Option ℤ}
    (spec : RoundSpec representable round) (z : representable 0) (up : representable 1)
    (down : representable (-1)) {n r : ℤ} (success : round n = some r) :
    r = 0 ↔ n = 0 := by
  constructor
  · intro hr
    by_contra hn
    exact nearest_nonzero_of_exact_nonzero up down (spec.nearest success) hn hr
  · intro hn
    subst n
    rw [spec.exact z] at success
    simpa using success.symm

/-- Integer-coordinate magnitude range for the finite IEEE binary32 encoding. -/
def Binary32Units (n : ℤ) : Prop :=
  n.natAbs < 2 ^ 23 ∨
    ∃ significand shift : ℕ,
      2 ^ 23 ≤ significand ∧ significand < 2 ^ 24 ∧ shift ≤ 253 ∧
        n.natAbs = significand * 2 ^ shift

/-- Zero and both least-subnormal signs are members of the binary32 lattice. -/
theorem binary32_neighbors :
    Binary32Units 0 ∧ Binary32Units 1 ∧ Binary32Units (-1) := by
  refine ⟨Or.inl ?_, Or.inl ?_, Or.inl ?_⟩ <;> decide

/-- The zero-magnitude rounding bridge specialized to the binary32 coordinate set. -/
theorem binary32_successful_round_zero_iff {round : ℤ → Option ℤ}
    (spec : RoundSpec Binary32Units round) {n r : ℤ} (success : round n = some r) :
    r = 0 ↔ n = 0 :=
  successful_round_zero_iff spec binary32_neighbors.1 binary32_neighbors.2.1
    binary32_neighbors.2.2 success

/-- Abstract RN addition with the two-negative-zero exception and explicit failure. -/
def finiteAdd (round : ℤ → Option ℤ) (left right : Word) : Option Word :=
  if left = .negZero ∧ right = .negZero then some .negZero
  else (round (left.units + right.units)).map Word.ofUnits

/-- A failed finite fold is absorbing. This value carries no infinity or NaN payload. -/
def advance (round : ℤ → Option ℤ) (state : Option Word) (input : Word) : Option Word :=
  state.bind (fun left => finiteAdd round left input)

/-- Successful accumulators are representable and use positive zero. -/
def Domain (representable : ℤ → Prop) : Option Word → Prop
  | none => True
  | some word => representable word.units ∧ word ≠ .negZero

/-- Two negative zeros stay negative. The other three zero pairs give positive zero. -/
theorem signed_zero_table {representable : ℤ → Prop} {round : ℤ → Option ℤ}
    (spec : RoundSpec representable round) (zero : representable 0) :
    finiteAdd round .negZero .negZero = some .negZero ∧
    finiteAdd round .negZero .posZero = some .posZero ∧
    finiteAdd round .posZero .negZero = some .posZero ∧
    finiteAdd round .posZero .posZero = some .posZero := by
  simp [finiteAdd, Word.units, Word.ofUnits, spec.exact zero]

/-- An exact cancellation outside the exceptional zero pair gives positive zero. -/
theorem exact_cancellation_is_posZero {representable : ℤ → Prop} {round : ℤ → Option ℤ}
    (spec : RoundSpec representable round) (zero : representable 0) (a b : Word)
    (normal : ¬ (a = .negZero ∧ b = .negZero)) (cancels : a.units + b.units = 0) :
    finiteAdd round a b = some .posZero := by
  simp [finiteAdd, normal, cancels, spec.exact zero, Word.ofUnits]

/-- Positive zero certifies exact cancellation and excludes the negative-zero pair. -/
theorem binary32_finite_add_posZero_iff {round : ℤ → Option ℤ}
    (spec : RoundSpec Binary32Units round) (a b : Word) :
    finiteAdd round a b = some .posZero ↔
      a.units + b.units = 0 ∧ ¬ (a = .negZero ∧ b = .negZero) := by
  by_cases twoNegative : a = .negZero ∧ b = .negZero
  · simp [finiteAdd, twoNegative]
  · constructor
    · intro result
      cases computed : round (a.units + b.units) with
      | none => simp [finiteAdd, twoNegative, computed] at result
      | some n =>
          have wordEq : Word.ofUnits n = .posZero := by
            simpa [finiteAdd, twoNegative, computed] using result
          have magnitude : n = 0 := calc
            n = (Word.ofUnits n).units := (units_ofUnits n).symm
            _ = 0 := congrArg Word.units wordEq
          exact ⟨(binary32_successful_round_zero_iff spec computed).mp magnitude, twoNegative⟩
    · intro result
      exact exact_cancellation_is_posZero spec binary32_neighbors.1 a b result.2 result.1

/-- Reachable successful states remain representable and cannot enter negative zero. -/
theorem advance_preserves_domain {representable : ℤ → Prop} {round : ℤ → Option ℤ}
    (spec : RoundSpec representable round) (state : Option Word) (input : Word)
    (inside : Domain representable state) : Domain representable (advance round state input) := by
  cases state with
  | none => trivial
  | some word =>
      have never := inside.2
      cases computed : round (word.units + input.units) with
      | none => simp [advance, finiteAdd, never, computed, Domain]
      | some n =>
          simpa [advance, finiteAdd, never, computed, Domain, units_ofUnits, ofUnits_ne_negZero]
            using (spec.nearest computed).1

/-- Either signed zero is inert for every reachable accumulator, including failure. -/
theorem advance_zero_of_domain {representable : ℤ → Prop} {round : ℤ → Option ℤ}
    (spec : RoundSpec representable round) (state : Option Word) (input : Word)
    (inside : Domain representable state) (zero : input.units = 0) :
    advance round state input = state := by
  cases state with
  | none => rfl
  | some word =>
      simp [advance, finiteAdd, inside.2, zero, spec.exact inside.1,
        ofUnits_units_of_ne_negZero word inside.2]

/-- Filtering both signs of zero from a rounded left fold preserves its result. -/
theorem ordered_zero_skip {representable : ℤ → Prop} {round : ℤ → Option ℤ}
    (spec : RoundSpec representable round) (zero : representable 0) (elements : List Word) :
    (elements.filter fun word => decide (word.units ≠ 0)).foldl (advance round)
        (some Word.posZero) =
      elements.foldl (advance round) (some Word.posZero) := by
  apply foldl_filter_eq_of_invariant (domain := Domain representable)
  · exact advance_preserves_domain spec
  · intro state input inside skip
    exact advance_zero_of_domain spec state input inside (by simpa using skip)
  · exact ⟨zero, by decide⟩

/-- Skipping positive zero is unsound when the initial bit pattern is negative zero. -/
theorem negative_start_counterexample {representable : ℤ → Prop}
    {round : ℤ → Option ℤ} (spec : RoundSpec representable round)
    (zero : representable 0) :
    [Word.posZero].foldl (advance round) (some Word.negZero) ≠
      ([] : List Word).foldl (advance round) (some Word.negZero) := by
  simp [advance, (signed_zero_table spec zero).2.1]

/-- A route and its entire vector cotangent. -/
structure RouteRow (Feature : Type*) where
  support : ℕ
  value : Feature → Word

def remap {Feature : Type*} (sentinel : ℕ) (dropRow : RouteRow Feature → Bool)
    (row : RouteRow Feature) : RouteRow Feature :=
  if dropRow row then { row with support := sentinel } else row

/-- The target bucket after remapping is the original stable subsequence with omitted rows. -/
theorem target_subsequence_after_remap {Feature : Type*} (target sentinel : ℕ)
    (different : sentinel ≠ target) (dropRow : RouteRow Feature → Bool)
    (rows : List (RouteRow Feature)) :
    ((rows.map (remap sentinel dropRow)).filter fun row => decide (row.support = target)) =
      rows.filter (fun row => decide (row.support = target) && !dropRow row) := by
  induction rows with
  | nil => rfl
  | cons row tail ih =>
      cases drop : dropRow row <;> simp [List.filter_cons, remap, drop, different, ih]

def routeAdvance {Feature : Type*} (round : ℤ → Option ℤ) (target : ℕ)
    (feature : Feature) (state : Option Word) (row : RouteRow Feature) : Option Word :=
  if row.support = target then advance round state (row.value feature) else state

/-- Sound all-feature erasure preserves each queried support-feature accumulator. -/
theorem sentinel_mask_preserves_fold {Feature : Type*} {representable : ℤ → Prop}
    {round : ℤ → Option ℤ} (spec : RoundSpec representable round) (zero : representable 0)
    (target sentinel : ℕ) (different : sentinel ≠ target) (feature : Feature)
    (dropRow : RouteRow Feature → Bool)
    (sound : ∀ row, dropRow row = true → ∀ f, (row.value f).units = 0)
    (rows : List (RouteRow Feature)) :
    (rows.map (remap sentinel dropRow)).foldl (routeAdvance round target feature)
        (some Word.posZero) =
      rows.foldl (routeAdvance round target feature) (some Word.posZero) := by
  apply foldl_map_eq_of_invariant (domain := Domain representable)
  · intro state row inside
    by_cases selected : row.support = target
    · simpa [routeAdvance, selected] using
        advance_preserves_domain spec state (row.value feature) inside
    · simpa [routeAdvance, selected] using inside
  · intro state row inside
    cases drop : dropRow row with
    | false => simp [remap, drop]
    | true =>
        have neutral := advance_zero_of_domain spec state (row.value feature) inside
          (sound row drop feature)
        simp [remap, drop, routeAdvance, different, neutral]
  · exact ⟨zero, by decide⟩

/-- The executable predicate examines every feature and disregards the sign of zero. -/
def exactZeroRow {features : ℕ} (row : RouteRow (Fin features)) : Bool :=
  decide (∀ f : Fin features, (row.value f).units = 0)

/-- A row is masked exactly when all feature coordinates have zero magnitude. -/
theorem exactZeroRow_iff {features : ℕ} (row : RouteRow (Fin features)) :
    exactZeroRow row = true ↔ ∀ f : Fin features, (row.value f).units = 0 := by
  simp [exactZeroRow]

/-- Bank-size sentinel masking preserves every in-range binary32 support-feature fold. -/
theorem binary32_exact_mask_preserves_fold {features bank target : ℕ}
    {round : ℤ → Option ℤ} (spec : RoundSpec Binary32Units round) (inRange : target < bank)
    (feature : Fin features) (rows : List (RouteRow (Fin features))) :
    (rows.map (remap bank exactZeroRow)).foldl (routeAdvance round target feature)
        (some Word.posZero) =
      rows.foldl (routeAdvance round target feature) (some Word.posZero) :=
  sentinel_mask_preserves_fold spec binary32_neighbors.1 target bank (ne_of_gt inRange) feature
    exactZeroRow (fun row h => (exactZeroRow_iff row).mp h) rows

/-- A false-positive row mask can erase the smallest nonzero binary32 contribution. -/
theorem binary32_false_positive_counterexample {round : ℤ → Option ℤ}
    (spec : RoundSpec Binary32Units round) :
    let row : RouteRow (Fin 1) := ⟨0, fun _ => .nonzero 1 (by decide)⟩
    ([row].map (remap 1 fun _ => true)).foldl (routeAdvance round 0 0) (some Word.posZero) ≠
      [row].foldl (routeAdvance round 0 0) (some Word.posZero) := by
  simp [remap, routeAdvance, advance, finiteAdd, Word.units, Word.ofUnits,
    spec.exact binary32_neighbors.2.1]

end KAM.ZeroCotangentFold
