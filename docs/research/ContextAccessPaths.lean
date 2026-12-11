import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace KAM.ContextAccessPaths

/-- Position indices along a causal dependency path. Layers may stay
at the same position, represented by an edge with equal indices. -/
inductive Path (edge : ℕ → ℕ → Prop) : ℕ → ℕ → Prop
  | refl (a : ℕ) : Path edge a a
  | step {a b c : ℕ} : edge a b → Path edge b c → Path edge a c

def restrict (edge : ℕ → ℕ → Prop) (boundary : ℕ) (enable : ℕ → Prop)
    (source dest : ℕ) : Prop :=
  edge source dest ∧ (boundary ≤ source ∨ dest < boundary ∨ enable dest)

theorem monotone {edge : ℕ → ℕ → Prop}
    (forward : ∀ a b, edge a b → a ≤ b) {a b : ℕ} (path : Path edge a b) : a ≤ b := by
  induction path with
  | refl => exact le_rfl
  | step link _ ih => exact (forward _ _ link).trans ih

theorem after_boundary {edge : ℕ → ℕ → Prop} {boundary : ℕ} {enable : ℕ → Prop}
    (forward : ∀ a b, edge a b → a ≤ b) {a b : ℕ} (path : Path edge a b)
    (h : boundary ≤ a) : Path (restrict edge boundary enable) a b := by
  induction path with
  | refl => exact .refl _
  | step link _ ih =>
      exact .step ⟨link, Or.inl h⟩ (ih (h.trans (forward _ _ link)))

/-- Each path that starts in the old prefix and reaches the scored recent
position can be retained by either the target-only or earlier-row access
mask. The path cannot reenter the old prefix after its first crossing. -/
theorem split {edge : ℕ → ℕ → Prop} {boundary a t : ℕ}
    (forward : ∀ i j, edge i j → i ≤ j) (path : Path edge a t)
    (old : a < boundary) (recent : boundary ≤ t) :
    Path (restrict edge boundary (fun j => j = t)) a t ∨
      Path (restrict edge boundary (fun j => j < t)) a t := by
  induction path with
  | refl => exact False.elim ((not_lt_of_ge recent) old)
  | @step source dest target link rest ih =>
      by_cases h : dest < boundary
      · rcases ih h recent with d | m
        · exact Or.inl (.step ⟨link, Or.inr (Or.inl h)⟩ d)
        · exact Or.inr (.step ⟨link, Or.inr (Or.inl h)⟩ m)
      · have hrecent : boundary ≤ dest := le_of_not_gt h
        rcases lt_or_eq_of_le (monotone forward rest) with lt | eq
        · exact Or.inr (.step ⟨link, Or.inr (Or.inr lt)⟩ (after_boundary forward rest hrecent))
        · exact Or.inl (.step ⟨link, Or.inr (Or.inr eq)⟩ (after_boundary forward rest hrecent))

/-- Disabling every crossing rules out any causal path from the older
prefix to a recent position. This statement concerns connectivity,
not the value assigned by a nonlinear attention network. -/
theorem blocked {edge : ℕ → ℕ → Prop} {boundary a t : ℕ}
    (path : Path (restrict edge boundary (fun _ => False)) a t)
    (old : a < boundary) (recent : boundary ≤ t) : False := by
  induction path with
  | refl => exact (not_lt_of_ge recent) old
  | step link _ ih =>
      rcases link.2 with h | h
      · exact (not_lt_of_ge h) old
      · rcases h with earlier | impossible
        · exact ih earlier recent
        · exact impossible

/-- Keeping position zero visible does not give a causal path from
the later old tokens to zero itself. This is the protected-key control. -/
theorem first_key_cannot_relay_later_input {edge : ℕ → ℕ → Prop}
    (forward : ∀ a b, edge a b → a ≤ b) {a : ℕ}
    (later : 0 < a) (path : Path edge a 0) : False :=
  (not_lt_of_ge (monotone forward path)) later

end KAM.ContextAccessPaths

#print axioms KAM.ContextAccessPaths.monotone
#print axioms KAM.ContextAccessPaths.after_boundary
#print axioms KAM.ContextAccessPaths.split
#print axioms KAM.ContextAccessPaths.blocked
#print axioms KAM.ContextAccessPaths.first_key_cannot_relay_later_input
