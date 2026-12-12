import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Role
variable {V : Type} (dot : V → V → ℝ) (U R : V → V)

-- An abstract pairing avoids choosing coordinates or the number of dimensions.
theorem role_invariant
    (iso : ∀ x y, dot (U x) (U y) = dot x y)
    (comm : ∀ y, R (U y) = U (R y)) (x y : V) :
    dot (U x) (R (U y)) = dot x (R y) := by
  rw [comm, iso]

theorem role_converse
    (iso : ∀ x y, dot (U x) (U y) = dot x y)
    (onto : Function.Surjective U)
    (sep : ∀ a b, (∀ x, dot x a = dot x b) → a = b)
    (same : ∀ x y, dot (U x) (R (U y)) = dot x (R y)) (y : V) :
    R (U y) = U (R y) := by
  apply sep
  intro z
  obtain ⟨x, hx⟩ := onto z
  rw [← hx, same, iso]

-- If every pair of embeddings is observed, one only needs the transformed
-- embeddings to separate the two possible outputs on that set.
theorem sampled {I : Type} (e : I → V)
    (iso : ∀ x y, dot (U x) (U y) = dot x y)
    (sep : ∀ a b, (∀ i, dot (U (e i)) a = dot (U (e i)) b) → a = b)
    (same : ∀ i j, dot (U (e i)) (R (U (e j))) = dot (e i) (R (e j))) (j : I) :
    R (U (e j)) = U (R (e j)) := by
  apply sep
  intro i
  rw [same, iso]

noncomputable section
variable (cc cd dc dd : ℝ)
def table := (cc - dc + (cd - dd)) / 2
def reader := (cc - cd + (dc - dd)) / 2
theorem total : table cc cd dc dd + reader cc cd dc dd = cc - dd := by
  unfold table reader
  ring
theorem gap : table cc cd dc dd - reader cc cd dc dd = cd - dc := by
  unfold table reader
  ring
theorem reader_sign (a : cc > cd) (b : dc > dd) : reader cc cd dc dd > 0 := by
  unfold reader
  linarith
end
end Role
#print axioms Role.role_invariant
#print axioms Role.role_converse
#print axioms Role.sampled
#print axioms Role.total
#print axioms Role.gap
#print axioms Role.reader_sign
