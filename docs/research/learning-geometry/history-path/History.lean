import Mathlib.Data.Nat.Basic

namespace History

variable {A B C D E : Type*}

/-- Agree on causal indices at most r positions behind the current input i. -/
def Agree (r i : ℕ) (x y : ℕ → A) : Prop :=
  ∀ j, j ≤ i → i ≤ j + r → x j = y j

/-- A transformation may use the absolute index. Locality concerns input dependence. -/
def Radius (r : ℕ) (f : (ℕ → A) → ℕ → B) : Prop :=
  ∀ i x y, Agree r i x y → f x i = f y i

theorem compose {s r : ℕ} {f : (ℕ → A) → ℕ → B} {g : (ℕ → B) → ℕ → C}
    (hf : Radius s f) (hg : Radius r g) : Radius (s + r) (g ∘ f) := by
  intro i x y h
  apply hg
  intro j hj hjr
  apply hf
  intro k hk hks
  apply h k <;> omega

theorem pointwise (a : ℕ → A → B) : Radius 0 (fun x i => a i (x i)) := by
  intro i x y h
  exact congrArg (a i) (h i (by omega) (by omega))

theorem twoLayers {p r : ℕ} {f : (ℕ → A) → ℕ → B} {g : (ℕ → B) → ℕ → C}
    {k : (ℕ → C) → ℕ → D} {a : (ℕ → D) → ℕ → E}
    (hf : Radius p f) (hg : Radius r g) (hk : Radius r k) (ha : Radius 0 a) :
    Radius (p + 2 * r) (a ∘ k ∘ g ∘ f) := by
  rw [show p + 2 * r = p + r + r + 0 by omega]
  exact compose (compose (compose hf hg) hk) ha

theorem sliding {w : ℕ} (hw : 0 < w) {f : (ℕ → A) → ℕ → B} {g : (ℕ → B) → ℕ → C}
    {k : (ℕ → C) → ℕ → D} {a : (ℕ → D) → ℕ → E}
    (hf : Radius 4 f) (hg : Radius (w - 1) g) (hk : Radius (w - 1) k) (ha : Radius 0 a) :
    Radius (2 * w + 2) (a ∘ k ∘ g ∘ f) := by
  rw [show 2 * w + 2 = 4 + 2 * (w - 1) by omega]
  exact twoLayers hf hg hk ha

theorem diagonal {f : (ℕ → A) → ℕ → B} {g : (ℕ → B) → ℕ → C}
    {k : (ℕ → C) → ℕ → D} {a : (ℕ → D) → ℕ → E}
    (hf : Radius 0 f) (hg : Radius 0 g) (hk : Radius 0 k) (ha : Radius 0 a)
    {x y : ℕ → A} {i : ℕ} (h : x i = y i) : a (k (g (f x))) i = a (k (g (f y))) i := by
  apply twoLayers hf hg hk ha
  intro j hj hj'
  have : j = i := by omega
  exact this.symm ▸ h

/-- A delay attains the edge of the permitted window. -/
def delay (r : ℕ) (x : ℕ → ℕ) (j : ℕ) := x (j - r)

theorem delayLocal (r : ℕ) : Radius r (delay r) := by
  intro i x y h
  apply h (i - r) <;> omega

theorem sharp {p r s : ℕ} (h : s < p + 2 * r) :
    ¬ Radius s (delay r ∘ delay r ∘ delay p) := by
  intro H
  have eq := H (p + 2*r) (fun _ => 0) (fun j => if j = 0 then 1 else 0) (by
    intro j hj hj'
    simp [show j ≠ 0 by omega])
  simp [Function.comp, delay, show p + 2*r - r - r - p = 0 by omega] at eq

/-- Strict suffix recomputation fills positions outside a fixed suffix identically. -/
def clip (r i : ℕ) (pad : A) (x : ℕ → A) (j : ℕ) :=
  if j ≤ i ∧ i ≤ j + r then x j else pad

theorem clipped (r : ℕ) (pad : A) (f : ℕ → (ℕ → A) → B) :
    Radius r (fun x i => f i (clip r i pad x)) := by
  intro i x y h
  have he : clip r i pad x = clip r i pad y := by
    funext j
    unfold clip
    split
    · rename_i h'
      exact h j h'.1 h'.2
    · rfl
  exact congrArg (f i) he

theorem recover {r s i : ℕ} (h : s ≤ r) {f : (ℕ → A) → ℕ → B}
    (hf : Radius s f) (x : ℕ → A) (pad : A) : f (clip r i pad x) i = f x i := by
  apply hf
  intro j hj hj'
  simp [clip, hj, show i ≤ j + r by omega]

def seen (x : ℕ → ℕ) (i : ℕ) : Prop := ∃ j ≤ i, x j = 1

theorem membershipUnbounded (r : ℕ) : ¬ Radius r seen := by
  intro h
  have eq := h (r + 1) (fun _ => 0) (fun j => if j = 0 then 1 else 0) (by
    intro j hj hj'
    simp [show j ≠ 0 by omega])
  have hm : seen (fun _ => 0) (r+1) := eq.symm ▸ ⟨0, by omega, rfl⟩
  simp [seen] at hm

/-- n is the length of the active contiguous run, capped at 4. -/
theorem lateFlag {i n : ℕ} (hi : 8 ≤ i) (hn : n ≤ 4) :
    (0 < n ∧ 2 * n ≤ i) ↔ 0 < n := by omega

/-- Once the first relevant index is at least 8, radius one there suffices. -/
theorem lateLayers {r i : ℕ} {f : (ℕ → A) → ℕ → B} {g : (ℕ → B) → ℕ → C}
    {k : (ℕ → C) → ℕ → D} {a : (ℕ → D) → ℕ → E}
    (hf : ∀ j, 8 ≤ j → ∀ x y, Agree 1 j x y → f x j = f y j)
    (hg : Radius r g) (hk : Radius r k) (ha : Radius 0 a)
    (hi : 8 + 2*r ≤ i) {x y : ℕ → A} (h : Agree (1 + 2*r) i x y) :
    a (k (g (f x))) i = a (k (g (f y))) i := by
  apply compose (compose hg hk) ha
  intro j hj hj'
  apply hf j (by omega)
  intro l hl hl'
  apply h l <;> omega

end History
#print axioms History.compose
#print axioms History.pointwise
#print axioms History.twoLayers
#print axioms History.sliding
#print axioms History.diagonal
#print axioms History.delayLocal
#print axioms History.sharp
#print axioms History.clipped
#print axioms History.recover
#print axioms History.membershipUnbounded
#print axioms History.lateFlag
#print axioms History.lateLayers
