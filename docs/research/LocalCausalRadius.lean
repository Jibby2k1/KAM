import Mathlib.Data.List.Basic
import Lean.Elab.Tactic.Omega

/-!
# Receptive field of finite-window causal layers

A bound is measured in previous tokens. A tokenwise read of a fixed dictionary
has radius zero even if its input determines the selected supports.
-/

namespace KAM.LocalCausalRadius

def Agree {A : Type*} (r t : ℕ) (x y : ℕ → A) : Prop :=
  ∀ j, j ≤ t → t ≤ j + r → x j = y j

def Local {A B : Type*} (r : ℕ) (f : (ℕ → A) → ℕ → B) : Prop :=
  ∀ x y t, Agree r t x y → f x t = f y t

theorem pointwise_radius_zero {A B : Type*} (f : ℕ → A → B) :
    Local 0 (fun x t => f t (x t)) := by
  intro x y t same
  exact congrArg (f t) (same t (by omega) (by omega))

theorem compose_radii {A B C : Type*} {r s : ℕ}
    {f : (ℕ → A) → ℕ → B} {g : (ℕ → B) → ℕ → C}
    (hf : Local r f) (hg : Local s g) :
    Local (r+s) (fun x => g (f x)) := by
  intro x y t same
  apply hg
  intro j jle jnear
  apply hf
  intro i ile inear
  exact same i (by omega) (by omega)

structure Layer (A : Type*) where
  radius : ℕ
  applyTo : (ℕ → A) → ℕ → A
  local_apply : Local radius applyTo

def run {A : Type*} : List (Layer A) → (ℕ → A) → ℕ → A
  | [], x => x
  | layer :: rest, x => run rest (layer.applyTo x)

theorem stack_radius {A : Type*} (layers : List (Layer A)) :
    Local (layers.map Layer.radius).sum (run layers) := by
  induction layers with
  | nil =>
    intro x y t same
    exact same t (by omega) (by omega)
  | cons layer layers inductionHypothesis =>
    change Local (layer.radius + (layers.map Layer.radius).sum)
      (fun x => run layers (layer.applyTo x))
    exact compose_radii (f := layer.applyTo) (g := run layers)
      layer.local_apply inductionHypothesis

theorem pointwise_read_preserves_radius {A B C : Type*} {r : ℕ}
    {encoder : (ℕ → A) → ℕ → B} (local_encoder : Local r encoder)
    (readFixed : ℕ → B → C) :
    Local r (fun x t => readFixed t (encoder x t)) := by
  simpa using compose_radii local_encoder (pointwise_radius_zero readFixed)

theorem indistinguishable_examples_force_an_error {A B : Type*} {r t : ℕ}
    {f : (ℕ → A) → ℕ → B} {x y : ℕ → A} {labelX labelY : B}
    (local_f : Local r f) (same : Agree r t x y) (different : labelX ≠ labelY) :
    f x t ≠ labelX ∨ f y t ≠ labelY := by
  by_cases first : f x t = labelX
  · right
    intro second
    exact different (first.symm.trans ((local_f x y t same).trans second))
  · exact Or.inl first

end KAM.LocalCausalRadius
