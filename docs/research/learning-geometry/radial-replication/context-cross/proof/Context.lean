import Mathlib.Data.Nat.Basic

namespace Context

abbrev Stream (A : Type) := ℕ → A

/-- The radius counts previous positions, excluding the current one. -/
def Agree {A : Type} (r i : ℕ) (x y : Stream A) : Prop :=
  ∀ j, j ≤ i → i ≤ j + r → x j = y j

def Local {A B : Type} (r : ℕ) (f : Stream A → Stream B) : Prop :=
  ∀ i x y, Agree r i x y → f x i = f y i

variable {A B C : Type} {r s : ℕ}

theorem compose {f : Stream A → Stream B} {g : Stream B → Stream C}
    (hf : Local r f) (hg : Local s g) :
    Local (r + s) (fun x => g (f x)) := by
  intro i x y h
  apply hg
  intro j hj hr
  apply hf
  intro k hk hs
  exact h k (by omega) (by omega)

theorem combine {f : Stream A → Stream B} {g : Stream A → Stream C}
    (hf : Local r f) (hg : Local s g)
    {D : Type} (op : ℕ → B → C → D) :
    Local (max r s) (fun x i => op i (f x i) (g x i)) := by
  intro i x y h
  change op i (f x i) (g x i) = op i (f y i) (g y i)
  rw [hf i x y (fun j hj hr => h j hj (by omega)),
      hg i x y (fun j hj hr => h j hj (by omega))]

/-- A block may use absolute position, but sees only its window.
    Subtraction clamps at zero. The index i lets a block ignore padded entries. -/
def window (r : ℕ) (op : ℕ → (Fin (r+1) → A) → B) (x : Stream A) (i : ℕ) : B :=
  op i (fun k => x (i-k.val))

theorem window_local (op : ℕ → (Fin (r+1) → A) → B) :
    Local r (window r op) := by
  intro i x y h
  apply congrArg (op i)
  funext k
  exact h (i-k.val) (by omega) (by omega)

structure Tags (T : Type) where
  ending : T → Bool
  inner : T → Bool

/-- Active bit and accumulated count after processing the first k lags. -/
def scan (tags : Tags A) (x : Stream A) (i : ℕ) : ℕ → Bool × ℕ
  | 0 => (tags.ending (x i), 0)
  | k+1 =>
    let prev := scan tags x i k
    let active := prev.1 && decide (k+1 ≤ i) && tags.inner (x (i-(k+1)))
    (active, prev.2 + active.toNat)

def flag (tags : Tags A) (x : Stream A) (i : ℕ) : Bool :=
  let n := (scan tags x i 4).2
  decide (0 < n ∧ 2*n ≤ i)

theorem scan_local (tags : Tags A) (k : ℕ) :
    Local k (fun x i => scan tags x i k) := by
  induction k with
  | zero =>
    intro i x y h
    simp only [scan, h i (by omega) (by omega)]
  | succ k ih =>
    intro i x y h
    have he : scan tags x i k = scan tags y i k :=
      ih i x y (fun j hj hr => h j hj (by omega))
    simp only [scan, he, h (i-(k+1)) (by omega) (by omega)]

theorem flag_local (tags : Tags A) : Local 4 (flag tags) := by
  intro i x y h
  have he : scan tags x i 4 = scan tags y i 4 := scan_local tags 4 i x y h
  simp only [flag, he]

theorem active_lag (a : Bool) (k : ℕ) (hk : 1 ≤ k) :
    k < a.toNat * 2 ↔ a = true ∧ k = 1 := by
  cases a <;> simp
  omega

/-- An input can read the current token and, only with the flag, its predecessor. -/
def encode (tags : Tags A) (embed : ℕ → A → Option A → B)
    (x : Stream A) (i : ℕ) : B :=
  embed i (x i) (if flag tags x i then some (x (i-1)) else none)

theorem encode_local (tags : Tags A) (embed : ℕ → A → Option A → B) :
    Local 4 (encode tags embed) := by
  intro i x y h
  simp only [encode, flag_local tags i x y h, h i (by omega) (by omega),
    h (i-1) (by omega) (by omega)]

structure Decoder (T H O : Type) where
  tags : Tags T
  embed : ℕ → T → Option T → H
  first : ℕ → (Fin 3 → H) → H
  gate : ℕ → H → Bool → H
  second : ℕ → (Fin 3 → H) → H
  readout : ℕ → H → O

def gated (m : Decoder A B C) (x : Stream A) (i : ℕ) : B :=
  m.gate i (window 2 m.first (encode m.tags m.embed x) i) (flag m.tags x i)

def logits (m : Decoder A B C) (x : Stream A) (i : ℕ) : C :=
  m.readout i (window 2 m.second (gated m x) i)

theorem gated_local (m : Decoder A B C) : Local 6 (gated m) :=
  combine (compose (encode_local m.tags m.embed) (window_local (r := 2) m.first))
    (flag_local m.tags) m.gate

theorem nine_tokens (m : Decoder A B C) : Local 8 (logits m) := by
  intro i x y h
  apply congrArg (m.readout i)
  exact compose (gated_local m) (window_local (r := 2) m.second) i x y h

theorem unchanged (m : Decoder A B C) (i : ℕ) (x y : Stream A)
    (h : ∀ j, i - 8 ≤ j → j ≤ i → x j = y j) : logits m x i = logits m y i :=
  nine_tokens m i x y (fun j hj hr => h j (by omega) hj)

end Context

namespace Context
variable {A B C : Type} {r s u v : ℕ}

theorem scan_count (tags : Tags A) (x : Stream A) (i k : ℕ) :
    (scan tags x i k).2 ≤ k := by
  induction k with
  | zero => simp [scan]
  | succ k ih =>
    simp only [scan]
    exact Nat.add_le_add ih (by cases ((scan tags x i k).1 &&
      decide (k+1 ≤ i) && tags.inner (x (i-(k+1)))) <;> decide)

theorem scan_positive (tags : Tags A) (x : Stream A) (i k : ℕ) (hk : 1 ≤ k) :
    0 < (scan tags x i k).2 ↔ (scan tags x i 1).1 = true := by
  have aux : ∀ t, (scan tags x i (t+1)).1 = true →
      (scan tags x i 1).1 = true := by
    intro t
    induction t with
    | zero => exact id
    | succ t ih =>
      intro h
      apply ih
      exact (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp h).1).1
  cases k with
  | zero => omega
  | succ t =>
    clear hk
    induction t with
    | zero =>
      simp only [scan]
      cases (tags.ending (x i) && decide (1 ≤ i) && tags.inner (x (i-1))) <;> decide
    | succ t ih =>
      let now := (scan tags x i (t+1+1)).1
      change 0 < (scan tags x i (t+1)).2 + now.toNat ↔ _
      have h : now = true → (scan tags x i 1).1 = true := aux (t+1)
      cases he : now with
      | false => exact ih
      | true => exact ⟨fun _ => h he, fun _ => Nat.succ_pos _⟩

theorem flag_after_eight (tags : Tags A) (x : Stream A) (i : ℕ) (hi : 8 ≤ i) :
    flag tags x i = (scan tags x i 1).1 := by
  have hb := scan_count tags x i 4
  have he : 2*(scan tags x i 4).2 ≤ i := by omega
  apply Bool.eq_iff_iff.mpr
  simp only [flag, decide_eq_true_eq, he, and_true]
  exact scan_positive tags x i 4 (by decide)

/-- A radius that holds only from position u onward. -/
def After (u r : ℕ) (f : Stream A → Stream B) : Prop :=
  ∀ i, u ≤ i → ∀ x y, Agree r i x y → f x i = f y i

theorem after_compose {f : Stream A → Stream B} {g : Stream B → Stream C}
    (hf : After u r f) (hg : Local s g) :
    After (u+s) (r+s) (fun x => g (f x)) := by
  intro i hi x y h
  apply hg
  intro j hj hr
  apply hf j (by omega)
  intro k hk hs
  exact h k (by omega) (by omega)

theorem flag_recent (tags : Tags A) : After 8 1 (flag tags) := by
  intro i hi x y h
  have he : scan tags x i 1 = scan tags y i 1 := scan_local tags 1 i x y h
  rw [flag_after_eight tags x i hi, flag_after_eight tags y i hi, he]

theorem encode_recent (tags : Tags A) (embed : ℕ → A → Option A → B) :
    After 8 1 (encode tags embed) := by
  intro i hi x y h
  simp only [encode, flag_recent tags i hi x y h, h i (by omega) (by omega),
    h (i-1) (by omega) (by omega)]

theorem gated_recent (m : Decoder A B C) : After 10 3 (gated m) := by
  intro i hi x y h
  have he := after_compose (encode_recent m.tags m.embed)
    (window_local (r := 2) m.first) i hi x y h
  have hf := flag_recent m.tags i (by omega) x y
    (fun j hj hr => h j hj (by omega))
  simp only [gated, he, hf]

theorem six_tokens (m : Decoder A B C) : After 12 5 (logits m) := by
  intro i hi x y h
  apply congrArg (m.readout i)
  exact after_compose (gated_recent m) (window_local (r := 2) m.second) i hi x y h

end Context

namespace Context

/-- Witnesses in the abstract class. Each block selects the oldest visible state. -/
def oldest : Decoder Bool Bool Bool where
  tags := ⟨fun _ => true, id⟩
  embed := fun _ _ p => p.isSome
  first := fun _ w => w 2
  gate := fun _ h _ => h
  second := fun _ w => w 2
  readout := fun _ h => h

theorem radius_seven_fails : ¬ Local 7 (logits oldest) := by
  intro h
  have he := h 11 (fun _ => true) (fun j => decide (j ≠ 3))
    (fun j _ hj => (decide_eq_true (show j ≠ 3 by omega)).symm)
  exact (by decide : logits oldest (fun _ => true) 11 ≠
    logits oldest (fun j => decide (j ≠ 3)) 11) he

theorem radius_four_fails_after_twelve : ¬ After 12 4 (logits oldest) := by
  intro h
  have he := h 12 (by decide) (fun _ => true) (fun j => decide (j ≠ 7))
    (fun j _ hj => (decide_eq_true (show j ≠ 7 by omega)).symm)
  exact (by decide : logits oldest (fun _ => true) 12 ≠
    logits oldest (fun j => decide (j ≠ 7)) 12) he

#print axioms compose
#print axioms combine
#print axioms window_local
#print axioms scan_local
#print axioms flag_local
#print axioms active_lag
#print axioms encode_local
#print axioms gated_local
#print axioms nine_tokens
#print axioms unchanged
#print axioms scan_count
#print axioms scan_positive
#print axioms flag_after_eight
#print axioms after_compose
#print axioms flag_recent
#print axioms encode_recent
#print axioms gated_recent
#print axioms six_tokens
#print axioms radius_seven_fails
#print axioms radius_four_fails_after_twelve
end Context
