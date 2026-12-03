import Mathlib.Data.Finset.Sort
import Mathlib.Data.Fintype.CardEmbedding
import Mathlib.Data.Fintype.Perm

namespace KAM.PreQueryRelay

variable {Source Host Query Output Message : Type*}

/-- The eventual host observation and query may each depend on the task world. -/
def Conflict (allows : Source → Host → Query → Prop)
    (answer : Source → Host → Query → Output) (x y : Source) : Prop :=
  ∃ h q, allows x h q ∧ allows y h q ∧ answer x h q ≠ answer y h q

def Decodes (allows : Source → Host → Query → Prop)
    (answer : Source → Host → Query → Output)
    (encode : Source → Message) (decode : Message → Host → Query → Output) : Prop :=
  ∀ x h q, allows x h q → decode (encode x) h q = answer x h q

theorem conflict_is_simple (allows : Source → Host → Query → Prop)
    (answer : Source → Host → Query → Output) :
    Symmetric (Conflict allows answer) ∧ Irreflexive (Conflict allows answer) := by
  exact ⟨fun _ _ ⟨h, q, hx, hy, ne⟩ => ⟨h, q, hy, hx, Ne.symm ne⟩,
    fun _ ⟨_, _, _, _, ne⟩ => ne rfl⟩

def ProperColoring (allows : Source → Host → Query → Prop)
    (answer : Source → Host → Query → Output) (color : Source → Message) : Prop :=
  ∀ ⦃x y⦄, Conflict allows answer x y → color x ≠ color y

/-- Exact zero-error decoding on every admitted input is equivalent to separating edges. -/
theorem exact_iff_separates (allows : Source → Host → Query → Prop)
    (answer : Source → Host → Query → Output) (fallback : Output)
    (encode : Source → Message) :
    (∃ decode, Decodes allows answer encode decode) ↔ ProperColoring allows answer encode := by
  classical
  constructor
  · rintro ⟨decode, valid⟩ x y ⟨h, q, hx, hy, different⟩ collision
    apply different
    rw [← valid x h q hx, ← valid y h q hy, collision]
  · intro separates
    let feasible (m : Message) (h : Host) (q : Query) (x : Source) :=
      encode x = m ∧ allows x h q
    let decode (m : Message) (h : Host) (q : Query) :=
      if witness : ∃ x, feasible m h q x
      then answer (Classical.choose witness) h q
      else fallback
    refine ⟨decode, ?_⟩
    intro x h q hx
    have witness : ∃ y, feasible (encode x) h q y := ⟨x, rfl, hx⟩
    change decode (encode x) h q = answer x h q
    dsimp only [decode]
    rw [dif_pos witness]
    by_contra different
    have vy := Classical.choose_spec witness
    exact separates ⟨h, q, vy.2, hx, different⟩ vy.1

/-- One-shot zero-error functional coding with decoder side information. -/
theorem exact_channel_iff_coloring (allows : Source → Host → Query → Prop)
    (answer : Source → Host → Query → Output) (fallback : Output) :
    (∃ (encode : Source → Message) (decode : Message → Host → Query → Output),
      Decodes allows answer encode decode) ↔
      ∃ (color : Source → Message), ProperColoring allows answer color := by
  constructor
  · rintro ⟨encode, decode, valid⟩
    exact ⟨encode, (exact_iff_separates allows answer fallback encode).mp ⟨decode, valid⟩⟩
  · rintro ⟨color, proper⟩
    obtain ⟨decode, valid⟩ := (exact_iff_separates allows answer fallback color).mpr
      proper
    exact ⟨color, decode, valid⟩

/-- Refining the observable host cannot invalidate an existing code when answers are preserved. -/
theorem decode_with_refined_host {Finer : Type*} (forget : Finer → Host)
    (old : Source → Host → Query → Prop) (new : Source → Finer → Query → Prop)
    (answer : Source → Host → Query → Output) (encode : Source → Message)
    (decode : Message → Host → Query → Output)
    (compatible : ∀ x h q, new x h q → old x (forget h) q)
    (valid : Decodes old answer encode decode) :
    Decodes new (fun x h q => answer x (forget h) q) encode
      (fun m h q => decode m (forget h) q) := by
  intro x h q hx
  exact valid x (forget h) q (compatible x h q hx)

abbrev Placement (Code : Type*) (k : Nat) := Fin k ↪ Code
abbrev Roster (Code : Type*) (k : Nat) := {s : Finset Code // s.card = k}

def roster {Code : Type*} {k : Nat} (x : Placement Code k) : Roster Code k :=
  ⟨Finset.univ.map x, by simp⟩

def seesRoster {Code : Type*} {k : Nat} (x : Placement Code k) (h : Roster Code k) (_ : Fin k) :
    Prop := roster x = h

def noRoster {Code : Type*} {k : Nat} (_ : Placement Code k) (_ : Unit) (_ : Fin k) : Prop :=
  True

def slotAnswer {Code H : Type*} {k : Nat} (x : Placement Code k) (_ : H) (q : Fin k) : Code :=
  x q

private theorem different_at_slot {Code : Type*} {k : Nat} {x y : Placement Code k}
    (different : x ≠ y) : ∃ q, x q ≠ y q := by
  classical
  by_contra! equal
  exact different (Function.Embedding.ext equal)

/-- The visible-roster graph is the disjoint union of complete roster fibers. -/
theorem visible_roster_conflict_iff {Code : Type*} {k : Nat} (x y : Placement Code k) :
    Conflict seesRoster slotAnswer x y ↔ roster x = roster y ∧ x ≠ y := by
  constructor
  · rintro ⟨h, q, hx, hy, ne⟩
    exact ⟨hx.trans hy.symm, fun same => ne (by rw [same])⟩
  · rintro ⟨h, ne⟩
    obtain ⟨q, dq⟩ := different_at_slot ne
    exact ⟨roster x, q, rfl, h.symm, dq⟩

/-- The hidden-roster graph has an edge between every two distinct placements. -/
theorem hidden_roster_conflict_iff {Code : Type*} {k : Nat} (x y : Placement Code k) :
    Conflict noRoster slotAnswer x y ↔ x ≠ y := by
  constructor
  · rintro ⟨h, q, _, _, ne⟩ same
    exact ne (by rw [same])
  · intro ne
    obtain ⟨q, dq⟩ := different_at_slot ne
    exact ⟨(), q, trivial, trivial, dq⟩

private def asRosterMap {Code : Type*} {k : Nat} (x : Placement Code k) (i : Fin k) :
    (roster x).1 :=
  ⟨x i, Finset.mem_map.mpr ⟨i, Finset.mem_univ _, rfl⟩⟩

private theorem asRosterMap_bijective {Code : Type*} {k : Nat} (x : Placement Code k) :
    Function.Bijective (asRosterMap x) := by
  constructor
  · intro i j h
    exact x.injective (congrArg Subtype.val h)
  · intro y
    obtain ⟨i, _, hi⟩ := Finset.mem_map.mp y.property
    exact ⟨i, Subtype.ext hi⟩

/-- The transmitted symbol identifies a placement relative to the public sorted roster. -/
noncomputable def relativeOrder {Code : Type*} [LinearOrder Code] {k : Nat}
    (x : Placement Code k) : Equiv.Perm (Fin k) :=
  (Equiv.ofBijective (asRosterMap x) (asRosterMap_bijective x)).trans
    ((roster x).1.orderIsoOfFin (roster x).2).toEquiv.symm

def restoreOrder {Code : Type*} [LinearOrder Code] {k : Nat}
    (p : Equiv.Perm (Fin k)) (h : Roster Code k) (q : Fin k) : Code :=
  h.1.orderEmbOfFin h.2 (p q)

/-- The same pre-query permutation answers all later slot queries. -/
theorem visible_roster_codec {Code : Type*} [LinearOrder Code] {k : Nat} :
    Decodes seesRoster slotAnswer (relativeOrder (Code := Code) (k := k)) restoreOrder := by
  intro x h q accepted
  change roster x = h at accepted
  subst h
  change ((roster x).1.orderEmbOfFin (roster x).2 (relativeOrder x q)) = x q
  rw [← Finset.coe_orderIsoOfFin_apply]
  change (↑(((roster x).1.orderIsoOfFin (roster x).2).toEquiv
    (((roster x).1.orderIsoOfFin (roster x).2).toEquiv.symm (asRosterMap x q)))) = x q
  rw [Equiv.apply_symm_apply]
  rfl

private def placeAt {Code : Type*} [LinearOrder Code] {k : Nat}
    (h : Roster Code k) (p : Equiv.Perm (Fin k)) : Placement Code k :=
  p.toEmbedding.trans (h.1.orderEmbOfFin h.2).toEmbedding

private theorem roster_placeAt {Code : Type*} [LinearOrder Code] {k : Nat}
    (h : Roster Code k) (p : Equiv.Perm (Fin k)) : roster (placeAt h p) = h := by
  apply Subtype.ext
  ext z
  change (z ∈ Finset.univ.map (placeAt h p)) ↔ z ∈ h.1
  rw [← Finset.map_orderEmbOfFin_univ h.1 h.2]
  simp only [Finset.mem_map, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨q, rfl⟩
    exact ⟨p q, rfl⟩
  · rintro ⟨q, rfl⟩
    refine ⟨p.symm q, ?_⟩
    change h.1.orderEmbOfFin h.2 (p (p.symm q)) = h.1.orderEmbOfFin h.2 q
    rw [Equiv.apply_symm_apply]

/-- Every placement of any one visible roster must use a different message. -/
theorem visible_roster_lower_bound {Code : Type*} [LinearOrder Code] {k : Nat}
    [Fintype Message] (h : Roster Code k) (encode : Placement Code k → Message)
    (decode : Message → Roster Code k → Fin k → Code)
    (valid : Decodes seesRoster slotAnswer encode decode) :
    k.factorial ≤ Fintype.card Message := by
  classical
  have inj : Function.Injective (fun p => encode (placeAt h p)) := by
    intro p r same
    change encode (placeAt h p) = encode (placeAt h r) at same
    apply Equiv.ext
    intro q
    have pp := valid (placeAt h p) h q (roster_placeAt h p)
    have rr := valid (placeAt h r) h q (roster_placeAt h r)
    rw [same, rr] at pp
    exact (h.1.orderEmbOfFin h.2).injective pp.symm
  simpa [Fintype.card_perm] using Fintype.card_le_of_injective _ inj

/-- Permutations of the visible roster use exactly k! available message states. -/
theorem visible_roster_attains {Code : Type*} [LinearOrder Code] {k : Nat} :
    ∃ (encode : Placement Code k → Equiv.Perm (Fin k))
      (decode : Equiv.Perm (Fin k) → Roster Code k → Fin k → Code),
      Decodes seesRoster slotAnswer encode decode ∧
      Fintype.card (Equiv.Perm (Fin k)) = k.factorial := by
  exact ⟨relativeOrder, restoreOrder, visible_roster_codec, by simp [Fintype.card_perm]⟩

/-- Without any roster observation, the full response profile must be distinct. -/
theorem hidden_roster_injective {Code : Type*} {k : Nat}
    (encode : Placement Code k → Message) (decode : Message → Unit → Fin k → Code)
    (valid : Decodes noRoster slotAnswer encode decode) : Function.Injective encode := by
  intro x y same
  apply Function.Embedding.ext
  intro q
  have hx := valid x () q trivial
  have hy := valid y () q trivial
  rw [same, hy] at hx
  exact hx.symm

theorem hidden_roster_lower_bound {Code : Type*} [Fintype Code] [DecidableEq Code]
    {k : Nat} [Fintype Message] (encode : Placement Code k → Message)
    (decode : Message → Unit → Fin k → Code)
    (valid : Decodes noRoster slotAnswer encode decode) :
    (Fintype.card Code).descFactorial k ≤ Fintype.card Message := by
  simpa using Fintype.card_le_of_injective encode (hidden_roster_injective encode decode valid)

/-- Sending the ordered placement is a matching construction for the hidden roster. -/
theorem hidden_roster_attains {Code : Type*} [Fintype Code] [DecidableEq Code] {k : Nat} :
    ∃ (encode : Placement Code k → Placement Code k)
      (decode : Placement Code k → Unit → Fin k → Code),
      Decodes noRoster slotAnswer encode decode ∧
      Fintype.card (Placement Code k) = (Fintype.card Code).descFactorial k :=
  ⟨id, slotAnswer, fun _ _ _ _ => rfl, by simp⟩

theorem two_visible_card_lower {Code : Type*} [LinearOrder Code] [Fintype Message]
    (h : Roster Code 2) (encode : Placement Code 2 → Message)
    (decode : Message → Roster Code 2 → Fin 2 → Code)
    (valid : Decodes seesRoster slotAnswer encode decode) :
    2 ≤ Fintype.card Message := by
  simpa using visible_roster_lower_bound h encode decode valid

theorem two_visible_orientation_bit {Code : Type*} [LinearOrder Code] :
    ∃ (encode : Placement Code 2 → Bool) (decode : Bool → Roster Code 2 → Fin 2 → Code),
      Decodes seesRoster slotAnswer encode decode := by
  classical
  have eq : Fintype.card (Equiv.Perm (Fin 2)) = Fintype.card Bool := by
    simp [Fintype.card_perm]
  let e := Fintype.equivOfCardEq eq
  refine ⟨fun x => e (relativeOrder x), fun b h q => restoreOrder (e.symm b) h q, ?_⟩
  intro x h q accepted
  simpa only [e.symm_apply_apply] using
    (show restoreOrder (e.symm (e (relativeOrder x))) h q = x q from by
      rw [e.symm_apply_apply]
      exact visible_roster_codec x h q accepted)

theorem two_hidden_card_lower {Code : Type*} [Fintype Code] [DecidableEq Code]
    [Fintype Message] (encode : Placement Code 2 → Message)
    (decode : Message → Unit → Fin 2 → Code)
    (valid : Decodes noRoster slotAnswer encode decode) :
    Fintype.card Code * (Fintype.card Code - 1) ≤ Fintype.card Message := by
  simpa [Nat.descFactorial_succ, Nat.mul_comm] using hidden_roster_lower_bound encode decode valid

theorem two_hidden_attains {Code : Type*} [Fintype Code] [DecidableEq Code] :
    ∃ (encode : Placement Code 2 → Placement Code 2)
      (decode : Placement Code 2 → Unit → Fin 2 → Code),
      Decodes noRoster slotAnswer encode decode ∧
      Fintype.card (Placement Code 2) = Fintype.card Code * (Fintype.card Code - 1) := by
  simpa [Nat.descFactorial_succ, Nat.mul_comm] using
    (hidden_roster_attains (Code := Code) (k := 2))

def cycleAllows (x h : Fin 5) (_ : Unit) : Prop := x = h ∨ x = h + 1

def cycleAnswer (x : Fin 5) (_ : Fin 5) (_ : Unit) : Fin 5 := x

private theorem cycle_edge (i : Fin 5) : Conflict cycleAllows cycleAnswer i (i + 1) := by
  refine ⟨i, (), Or.inl rfl, Or.inr rfl, ?_⟩
  have different : ∀ j : Fin 5, j ≠ j + 1 := by decide
  exact different i

private theorem bool_equal_after_two {a b c : Bool} (ab : a ≠ b) (bc : b ≠ c) : a = c := by
  cases a <;> cases b <;> cases c <;> simp_all

/-- Each observation admits two possible states, yet their overlapping fibers need three colors. -/
theorem overlapping_host_not_two :
    ¬ ∃ (encode : Fin 5 → Bool) (decode : Bool → Fin 5 → Unit → Fin 5),
      Decodes cycleAllows cycleAnswer encode decode := by
  rintro ⟨encode, decode, valid⟩
  have proper := (exact_iff_separates cycleAllows cycleAnswer 0 encode).mp ⟨decode, valid⟩
  have h02 := bool_equal_after_two (proper (cycle_edge 0)) (proper (cycle_edge 1))
  have h24 := bool_equal_after_two (proper (cycle_edge 2)) (proper (cycle_edge 3))
  exact proper (cycle_edge 4) (h02.trans h24).symm

def cycleColor (x : Fin 5) : Fin 3 := if x = 4 then 2 else if x.val % 2 = 0 then 0 else 1

theorem overlapping_host_three_suffices :
    ∃ (encode : Fin 5 → Fin 3) (decode : Fin 3 → Fin 5 → Unit → Fin 5),
      Decodes cycleAllows cycleAnswer encode decode := by
  apply (exact_channel_iff_coloring cycleAllows cycleAnswer 0).mpr
  refine ⟨cycleColor, ?_⟩
  intro x y edge
  obtain ⟨h, _, hx, hy, ne⟩ := edge
  have good : ∀ a b c : Fin 5,
      cycleAllows a c () → cycleAllows b c () → a ≠ b → cycleColor a ≠ cycleColor b := by
    unfold cycleAllows cycleColor
    decide
  exact good x y h hx hy ne

end KAM.PreQueryRelay
