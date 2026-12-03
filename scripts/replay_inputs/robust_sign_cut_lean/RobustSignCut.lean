import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Basic
import Mathlib.Data.Fintype.Basic

namespace KAM.RobustSignCut

variable {V E : Type*} [DecidableEq E]

/-- Each measured edge carries its two endpoints. Repeated measurements can be separate edges. -/
structure Tape (V E : Type*) where
  left : E → V
  right : E → V

def edgeWord (G : Tape V E) (s : V → Bool) (e : E) : Bool :=
  Bool.xor (s (G.left e)) (s (G.right e))

def target (s : V → Bool) (u v : V) : Bool := Bool.xor (s u) (s v)

def disagree (observed : Finset E) (a b : E → Bool) : Finset E :=
  observed.filter (fun e => a e ≠ b e)

def distance (observed : Finset E) (a b : E → Bool) : ℕ := (disagree observed a b).card

def crosses (G : Tape V E) (observed : Finset E) (flip : V → Bool) : Finset E :=
  observed.filter (fun e => flip (G.left e) ≠ flip (G.right e))

omit [DecidableEq E] in
theorem distance_symm (observed : Finset E) (a b : E → Bool) :
    distance observed a b = distance observed b a := by
  unfold distance
  congr 1
  ext e
  simp [disagree, ne_comm]

theorem distance_triangle (observed : Finset E) (a b c : E → Bool) :
    distance observed a c ≤ distance observed a b + distance observed b c := by
  have sub : disagree observed a c ⊆ disagree observed a b ∪ disagree observed b c := by
    intro e he
    obtain ⟨mem, diff⟩ := Finset.mem_filter.mp he
    by_cases eq : a e = b e
    · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨mem, fun h => diff (eq.trans h)⟩)
    · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨mem, eq⟩)
  exact (Finset.card_le_card sub).trans (Finset.card_union_le _ _)

/-- A received tape can lie inside both error balls exactly at the summed radius. -/
theorem common_observation_iff (observed : Finset E) (a b : E → Bool) (r t : ℕ) :
    (∃ y : E → Bool, distance observed a y ≤ r ∧ distance observed b y ≤ t) ↔
    distance observed a b ≤ r + t := by
  constructor
  · rintro ⟨y, hy₁, hy₂⟩
    calc
      distance observed a b ≤ distance observed a y + distance observed y b := distance_triangle _ _ _ _
      _ ≤ r + t := Nat.add_le_add hy₁ ((distance_symm observed b y) ▸ hy₂)
  · intro hab
    let diffs := disagree observed a b
    let chosen := min r diffs.card
    obtain ⟨flipped, sub, size⟩ := Finset.exists_subset_card_eq (min_le_right r diffs.card)
    let y := fun e => if e ∈ flipped then b e else a e
    have ld : disagree observed a y = flipped := by
      ext e
      by_cases h : e ∈ flipped
      · have h' := Finset.mem_filter.mp (sub h)
        simp [disagree, y, h, h'.1, h'.2]
      · simp [disagree, y, h]
    have rd : disagree observed b y = diffs \ flipped := by
      ext e
      by_cases h : e ∈ flipped
      · simp [disagree, y, h]
      · simp [diffs, disagree, y, h, ne_comm]
    refine ⟨y, ?_, ?_⟩
    · rw [distance, ld, size]
      exact min_le_left _ _
    · rw [distance, rd, Finset.card_sdiff sub, size]
      change diffs.card ≤ r + t at hab
      change diffs.card - chosen ≤ t
      dsimp [chosen]
      omega

omit [DecidableEq E] in
theorem edge_disagreement_is_cut (G : Tape V E) (observed : Finset E) (a b : V → Bool) :
    disagree observed (edgeWord G a) (edgeWord G b) = crosses G observed (fun v => Bool.xor (a v) (b v)) := by
  ext e
  simp only [disagree, crosses, Finset.mem_filter, edgeWord]
  cases a (G.left e) <;> cases a (G.right e) <;>
    cases b (G.left e) <;> cases b (G.right e) <;> simp [Bool.xor]

theorem target_disagreement_is_separation (a b : V → Bool) (u v : V) :
    target a u v ≠ target b u v ↔ Bool.xor (a u) (b u) ≠ Bool.xor (a v) (b v) := by
  unfold target
  cases a u <;> cases a v <;> cases b u <;> cases b v <;> simp [Bool.xor]

def robust (G : Tape V E) (observed : Finset E) (u v : V) (r : ℕ) : Prop :=
  ∀ (a b : V → Bool) (y : E → Bool),
    distance observed (edgeWord G a) y ≤ r → distance observed (edgeWord G b) y ≤ r →
    target a u v = target b u v

/-- Every possible damaged tape determines the held product iff every separating cut is large. -/
theorem robust_iff_separating_cuts (G : Tape V E) (observed : Finset E) (u v : V) (r : ℕ) :
    robust G observed u v r ↔ ∀ flip : V → Bool, flip u ≠ flip v → 2 * r < (crosses G observed flip).card := by
  constructor
  · intro safe flip sep
    by_contra small
    let a := fun _ : V => false
    have cut : distance observed (edgeWord G a) (edgeWord G flip) = (crosses G observed flip).card := by
      unfold distance
      rw [edge_disagreement_is_cut]
      simp [a]
    have close : distance observed (edgeWord G a) (edgeWord G flip) ≤ r+r := by rw [cut]; omega
    obtain ⟨y, one, two⟩ := (common_observation_iff _ _ _ _ _).2 close
    have equal := safe a flip y one two
    have opp : target a u v ≠ target flip u v := (target_disagreement_is_separation ..).2 (by simpa [a] using sep)
    exact opp equal
  · intro cuts a b y ha hb
    by_contra opp
    have sep := (target_disagreement_is_separation a b u v).1 opp
    have big := cuts (fun x => Bool.xor (a x) (b x)) sep
    have small := (common_observation_iff _ _ _ _ _).1 ⟨y, ha, hb⟩
    unfold distance at small
    rw [edge_disagreement_is_cut] at small
    omega

omit [DecidableEq E] in
theorem robust_iff_decoder_exists (G : Tape V E) (observed : Finset E) (u v : V) (r : ℕ) :
    robust G observed u v r ↔
      ∃ decode : (E → Bool) → Bool, ∀ a y, distance observed (edgeWord G a) y ≤ r → decode y = target a u v := by
  classical
  constructor
  · intro safe
    let one := fun y : E → Bool => ∃ b : V → Bool, distance observed (edgeWord G b) y ≤ r ∧ target b u v = true
    refine ⟨fun y => if one y then true else false, ?_⟩
    intro a y ha
    by_cases yes : one y
    · obtain ⟨b, hb, target_one⟩ : one y := yes
      have target_value := (safe a b y ha hb).trans target_one
      have exists_one : one y := ⟨b, hb, target_one⟩
      simp [exists_one, target_value]
    · cases target_value : target a u v with
      | false => simp [yes]
      | true => exact (yes ⟨a, ha, target_value⟩).elim
  · rintro ⟨decode, correct⟩ a b y ha hb
    exact (correct a y ha).symm.trans (correct b y hb)

theorem crosses_erase (G : Tape V E) (observed erased : Finset E) (flip : V → Bool) :
    crosses G (observed \ erased) flip = crosses G observed flip \ erased := by
  ext e
  simp only [crosses, Finset.mem_filter, Finset.mem_sdiff]
  exact ⟨fun ⟨⟨a, b⟩, c⟩ => ⟨⟨a, c⟩, b⟩, fun ⟨⟨a, b⟩, c⟩ => ⟨⟨a, c⟩, b⟩⟩

/-- The adversary may disclose the sites of erasures and silently change retained bits. -/
def robustWithErasures (G : Tape V E) (observed : Finset E) (u v : V) (r s : ℕ) : Prop :=
  ∀ erased ⊆ observed, erased.card ≤ s → robust G (observed \ erased) u v r

theorem robust_with_erasures_iff (G : Tape V E) (observed : Finset E) (u v : V) (r s : ℕ) :
    robustWithErasures G observed u v r s ↔
      ∀ flip : V → Bool, flip u ≠ flip v → 2 * r + s < (crosses G observed flip).card := by
  constructor
  · intro safe flip sep
    by_contra small
    let edges := crosses G observed flip
    obtain ⟨erased, within, size⟩ := Finset.exists_subset_card_eq (min_le_right s edges.card)
    have original : erased ⊆ observed := fun _ h => (Finset.mem_filter.mp (within h)).1
    have allowed : erased.card ≤ s := by rw [size]; exact min_le_left _ _
    have always := (robust_iff_separating_cuts ..).1 (safe erased original allowed) flip sep
    rw [crosses_erase, Finset.card_sdiff within, size] at always
    change 2 * r < edges.card - min s edges.card at always
    change ¬ 2 * r + s < edges.card at small
    omega
  · intro cuts erased _ allowed
    apply (robust_iff_separating_cuts ..).2
    intro flip sep
    have orig := cuts flip sep
    have retained := Finset.card_le_card_sdiff_add_card (s := crosses G observed flip) (t := erased)
    rw [crosses_erase]
    omega

end KAM.RobustSignCut
