import Mathlib.Algebra.Group.Defs
import Mathlib.Tactic.Abel

namespace ContextAssignment

variable {C T G : Type*} [AddCommGroup G]

/-- Log-score of an observed two-target assignment minus its swapped score. -/
def margin (z : C → T → G) (x y : C) (a b : T) : G :=
  (z x a - z x b) + (z y b - z y a)

/-- Token biases and context-wise normalization constants cancel together. -/
theorem margin_add_offsets (z : C → T → G) (r : C → G) (s : T → G)
    (x y : C) (a b : T) :
    margin (fun i j => z i j + r i + s j) x y a b = margin z x y a b := by
  simp only [margin, sub_eq_add_neg, neg_add_rev]
  abel

/-- The anchored rectangle interactions distinguish logit tables up to
    a context offset and a token bias. Only one anchor per axis is needed. -/
theorem same_anchored_margins_iff (z w : C → T → G) (x₀ : C) (a₀ : T) :
    (∀ x a, margin z x x₀ a a₀ = margin w x x₀ a a₀) ↔
      ∃ (r : C → G) (s : T → G), ∀ x a, z x a = w x a + r x + s a := by
  constructor
  · intro h
    let r : C → G := fun x => z x a₀ - w x a₀
    let s : T → G := fun a => (z x₀ a - w x₀ a) - r x₀
    refine ⟨r, s, ?_⟩
    intro x a
    have hz : z x a = margin z x x₀ a a₀ + z x a₀ + z x₀ a - z x₀ a₀ := by
      unfold margin
      abel
    rw [hz, h x a]
    dsimp [margin, r, s]
    simp only [sub_eq_add_neg, neg_add_rev]
    abel
  · rintro ⟨r, s, h⟩ x a
    have heq : z = fun i j => w i j + r i + s j := funext fun i => funext (h i)
    rw [heq, margin_add_offsets]

end ContextAssignment

#print axioms ContextAssignment.margin_add_offsets
#print axioms ContextAssignment.same_anchored_margins_iff
