import Mathlib.Data.Nat.Basic

namespace PrefixRadius

/-- An output can depend on earlier slots whose supplied coordinate lies within r. -/
def LocalAt {A B : Type*} (position : ℕ → ℕ) (r : ℕ)
    (f : (ℕ → A) → ℕ → B) : Prop :=
  ∀ x y i, (∀ j, position i - r ≤ position j → j ≤ i → x j = y j) → f x i = f y i

abbrev Local {A B : Type*} (r : ℕ) (f : (ℕ → A) → ℕ → B) : Prop :=
  LocalAt id r f

/-- Through successive local layers, coordinate dependency radii add. -/
theorem compose_local {A B C : Type*} {position : ℕ → ℕ} {r s : ℕ}
    {f : (ℕ → A) → ℕ → B} {g : (ℕ → B) → ℕ → C}
    (hf : LocalAt position r f) (hg : LocalAt position s g) :
    LocalAt position (r + s) (fun x => g (f x)) := by
  intro x y i h
  apply hg
  intro j hji hj
  apply hf
  intro k hkj hk
  apply h
  · omega
  · omega

theorem preserve_suffix {A B : Type*} {position : ℕ → ℕ} {r cutoff : ℕ}
    {f : (ℕ → A) → ℕ → B}
    (hf : LocalAt position r f) (x y : ℕ → A)
    (hxy : ∀ j, cutoff ≤ position j → x j = y j)
    (i : ℕ) (hi : cutoff + r ≤ position i) : f x i = f y i := by
  apply hf
  intro j hj _
  apply hxy
  omega

def stack {A : Type*} : List (ℕ × ((ℕ → A) → ℕ → A)) → (ℕ → A) → ℕ → A
  | [], x => x
  | layer :: layers, x => stack layers (layer.2 x)

/-- A variable number of local layers has total coordinate radius equal
    to the sum of the declared bounds as a sufficient upper bound. -/
theorem stack_local {A : Type*} (position : ℕ → ℕ)
    (layers : List (ℕ × ((ℕ → A) → ℕ → A)))
    (h : ∀ layer ∈ layers, LocalAt position layer.1 layer.2) :
    LocalAt position (layers.map Prod.fst).sum (stack layers) := by
  induction layers with
  | nil =>
    intro x y i hi
    exact hi i (Nat.sub_le _ _) (Nat.le_refl _)
  | cons layer layers ih =>
    have hhead := h layer (by simp)
    have htail := ih fun l hl => h l (by simp [hl])
    change LocalAt position (layer.1 + (layers.map Prod.fst).sum)
      (fun x => stack layers (layer.2 x))
    exact compose_local (f := layer.2) (g := stack layers) hhead htail

def delay {A : Type*} (r : ℕ) (x : ℕ → A) (i : ℕ) : A := x (i - r)

theorem delay_local (r : ℕ) : Local r (delay (A := Bool) r) := by
  intro x y i h
  exact h (i - r) (Nat.le_refl _) (Nat.sub_le _ _)

/-- The radius sum is sharp, even for Boolean hidden states. -/
theorem radius_sum_sharp (r s t : ℕ) (ht : t < r + s) :
    ¬ Local t (fun x : ℕ → Bool => delay s (delay r x)) := by
  intro h
  have heq := h (fun _ => false) (fun j => decide (j = 0)) (r + s) (by
    intro j hj _
    change r + s - t ≤ j at hj
    have hne : j ≠ 0 := by omega
    simp [hne])
  simp [delay] at heq

end PrefixRadius

#print axioms PrefixRadius.compose_local
#print axioms PrefixRadius.preserve_suffix
#print axioms PrefixRadius.stack_local
#print axioms PrefixRadius.delay_local
#print axioms PrefixRadius.radius_sum_sharp
