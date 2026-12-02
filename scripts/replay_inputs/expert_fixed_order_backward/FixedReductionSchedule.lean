import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Data.Int.Basic
import Mathlib.Data.List.Basic

/-! Fixed evaluation schedules isolate arithmetic order from physical row placement. -/
namespace KAM.FixedReductionSchedule

inductive Schedule where
  | zero
  | leaf (index : Nat)
  | combine (left right : Schedule)

def Schedule.inputs : Schedule → List Nat
  | .zero => []
  | .leaf i => [i]
  | .combine s t => s.inputs ++ t.inputs

def Schedule.eval {A : Type*} (zero : A) (op : A → A → A)
    (input : Nat → A) : Schedule → A
  | .zero => zero
  | .leaf i => input i
  | .combine s t => op (s.eval zero op input) (t.eval zero op input)

/-- The same deterministic operation tree requires agreement only at the leaves it reads. -/
theorem eval_congr_on_inputs {A : Type*} (s : Schedule) (zero : A) (op : A → A → A)
    (x y : Nat → A) (h : ∀ i ∈ s.inputs, x i = y i) :
    s.eval zero op x = s.eval zero op y := by
  induction s with
  | zero => rfl
  | leaf i =>
    exact h i (by simp [Schedule.inputs])
  | combine u v hu hv =>
    simp only [Schedule.eval]
    rw [hu, hv]
    · intro i hi
      exact h i (by simp [Schedule.inputs, hi])
    · intro i hi
      exact h i (by simp [Schedule.inputs, hi])

/-- Two active rows with unrelated physical addresses evaluate identically under exact gathering. -/
theorem placed_rows_agree {A : Type*} (s : Schedule) (zero : A) (op : A → A → A)
    (original compact : Nat → Nat → A) (r q : Nat)
    (h : ∀ k ∈ s.inputs, original r k = compact q k) :
    s.eval zero op (original r) = s.eval zero op (compact q) :=
  eval_congr_on_inputs s zero op _ _ h

def foldPartitions {A : Type*} (zero : A) (op : A → A → A)
    (input : Nat → A) (parts : List Schedule) : A :=
  (parts.map (Schedule.eval zero op input)).foldl op zero

/-- Two-stage reduction can preserve output across placements without any associativity axiom. -/
theorem partition_placement_agrees {A : Type*} (zero : A) (op : A → A → A)
    (parts : List Schedule) (x y : Nat → A)
    (h : ∀ s ∈ parts, ∀ i ∈ s.inputs, x i = y i) :
    foldPartitions zero op x parts = foldPartitions zero op y parts := by
  unfold foldPartitions
  have mapped : parts.map (Schedule.eval zero op x) = parts.map (Schedule.eval zero op y) := by
    apply List.map_congr_left
    intro s hS
    exact eval_congr_on_inputs s zero op x y (h s hS)
  rw [mapped]

/-- In associative additive arithmetic, summing the partitions equals summing the flattened rows. -/
theorem exact_partition_sum {A : Type*} [AddMonoid A] (parts : List (List A)) :
    (parts.map List.sum).sum = parts.flatten.sum := by
  induction parts with
  | nil => rfl
  | cons first rest ih =>
    change first.sum + (rest.map List.sum).sum = (first ++ rest.flatten).sum
    rw [List.sum_append, ih]

/-- A tree read with exact addition computes the sum of its leaves in traversal order. -/
theorem exact_tree_sum {A : Type*} [AddMonoid A] (s : Schedule) (x : Nat → A) :
    s.eval 0 (· + ·) x = (s.inputs.map x).sum := by
  induction s with
  | zero => rfl
  | leaf i => simp [Schedule.eval, Schedule.inputs]
  | combine u v hu hv =>
    change u.eval 0 (· + ·) x + v.eval 0 (· + ·) x = ((u.inputs ++ v.inputs).map x).sum
    rw [List.map_append, List.sum_append, hu, hv]

/-- A local integer model of nearest-even rounding on a grid that changes at magnitude 256. -/
def localRound (z : Int) : Int :=
  if z < -255 ∨ 255 < z then
    if z % 4 = 1 then z - 1 else if z % 4 = 3 then z + 1 else z
  else z

def roundAdd (a b : Int) : Int := localRound (a + b)

theorem positive_tie_rounds_to_even : roundAdd 256 1 = 256 := by decide

theorem negative_tie_rounds_to_even : roundAdd (-256) (-1) = -256 := by decide

/-- The same three leaves can differ when only the deterministic arithmetic tree changes. -/
theorem rounded_grouping_differs :
    roundAdd (roundAdd 256 1) (-256) = 0 ∧
    roundAdd 256 (roundAdd 1 (-256)) = 1 := by decide

theorem rounded_addition_is_not_associative :
    ¬ (∀ x y z : Int, roundAdd (roundAdd x y) z = roundAdd x (roundAdd y z)) := by
  intro h
  have witness := h 256 1 (-256)
  rw [rounded_grouping_differs.1, rounded_grouping_differs.2] at witness
  exact Int.zero_ne_one witness

end KAM.FixedReductionSchedule
