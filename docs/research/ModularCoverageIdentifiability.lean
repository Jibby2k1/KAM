import Mathlib.Algebra.Field.Basic
import Mathlib.Logic.Relation

namespace KAM.ModularCoverageIdentifiability

/-- A sampled self-pair anchors one latent value. Equal additive edge labels then fix
    every latent reachable from that vertex. The field has characteristic different from two. -/
theorem additive_latents_unique {V R : Type*} [Field R] (two_nonzero : (2 : R) ≠ 0)
    (edge : V → V → Prop) (anchor : V) (diagonal : edge anchor anchor)
    (reachable : ∀ v, Relation.ReflTransGen edge anchor v)
    (f g : V → R) (agreement : ∀ a b, edge a b → f a + f b = g a + g b) :
    f = g := by
  have at_anchor : f anchor = g anchor := by
    apply mul_left_cancel₀ two_nonzero
    simpa only [two_mul] using agreement anchor anchor diagonal
  funext v
  induction reachable v with
  | refl => exact at_anchor
  | tail _ last equality =>
    have labels_equal := agreement _ _ last
    rw [equality] at labels_equal
    exact add_left_cancel labels_equal

end KAM.ModularCoverageIdentifiability
