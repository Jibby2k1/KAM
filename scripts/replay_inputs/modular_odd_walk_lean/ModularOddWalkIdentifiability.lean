import Mathlib.Algebra.Field.Basic
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Algebra.Ring.Parity
import Mathlib.Data.Real.Basic
import Mathlib.Logic.Relation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.ModularOddWalkIdentifiability

/-- A directed walk whose edge count is part of its type. Vertices may repeat. -/
inductive Walk {V : Type*} (edge : V → V → Prop) : V → V → ℕ → Prop where
  | nil (vertex : V) : Walk edge vertex vertex 0
  | cons {a b c : V} {n : ℕ} :
      edge a b → Walk edge b c n → Walk edge a c (n + 1)

/-- Forgetting the length recovers ordinary directed reachability. -/
theorem walk_reaches {V : Type*} {edge : V → V → Prop} {a b : V} {n : ℕ}
    (walk : Walk edge a b n) : Relation.ReflTransGen edge a b := by
  induction walk with
  | nil _ => exact .refl
  | cons first _ rest => exact rest.head first

/-- Equal observed sums transport the latent discrepancy with one sign flip per edge. -/
theorem alternating_disagreement {V R : Type*} [Ring R] {edge : V → V → Prop}
    (f g : V → R) (agreement : ∀ a b, edge a b → f a + f b = g a + g b)
    {a b : V} {n : ℕ} (walk : Walk edge a b n) :
    f a - g a = (-1 : R) ^ n * (f b - g b) := by
  induction walk with
  | nil v => simp
  | @cons a b c n first _ tail =>
      have hf : (f a - g a) + (f b - g b) = 0 := by
        rw [sub_add_sub_comm, agreement a b first, sub_self]
      calc
        f a - g a = -(f b - g b) := eq_neg_of_add_eq_zero_left hf
        _ = (-1 : R) ^ (n + 1) * (f c - g c) := by rw [tail, pow_succ]; simp

/-- An odd closed walk anchors its base vertex when two is nonzero. -/
theorem odd_closed_walk_anchors {V R : Type*} [Field R] (two_ne_zero : (2 : R) ≠ 0)
    {edge : V → V → Prop} (f g : V → R)
    (agreement : ∀ a b, edge a b → f a + f b = g a + g b)
    {a : V} {length : ℕ} (walk : Walk edge a a length) (odd : Odd length) :
    f a = g a := by
  have parity := alternating_disagreement f g agreement walk
  rw [odd.neg_one_pow, neg_one_mul] at parity
  have twice : (2 : R) * (f a - g a) = 0 := by
    rw [two_mul]
    calc
      (f a - g a) + (f a - g a) = (f a - g a) + -(f a - g a) :=
        congrArg ((f a - g a) + ·) parity
      _ = 0 := add_neg_cancel _
  exact sub_eq_zero.mp ((mul_eq_zero.mp twice).resolve_left two_ne_zero)

/-- The anchor fixes every vertex reachable by a directed walk of any length. -/
theorem equal_on_reachable_from_odd_walk {V R : Type*} [Field R]
    (two_ne_zero : (2 : R) ≠ 0) {edge : V → V → Prop} (f g : V → R)
    (agreement : ∀ a b, edge a b → f a + f b = g a + g b)
    {a b : V} {length : ℕ} (closed : Walk edge a a length) (odd : Odd length)
    (reachable : Relation.ReflTransGen edge a b) : f b = g b := by
  induction reachable with
  | refl => exact odd_closed_walk_anchors two_ne_zero f g agreement closed odd
  | tail _ last equality =>
      have labels_equal := agreement _ _ last
      rw [equality] at labels_equal
      exact add_left_cancel labels_equal

/-- A single odd closed walk and reachability of every vertex suffice for identification. -/
theorem additive_latents_unique_of_odd_closed_walk {V R : Type*} [Field R]
    (two_ne_zero : (2 : R) ≠ 0) {edge : V → V → Prop} (f g : V → R)
    (agreement : ∀ a b, edge a b → f a + f b = g a + g b)
    {anchor : V} {length : ℕ} (closed : Walk edge anchor anchor length) (odd : Odd length)
    (reachable : ∀ v, Relation.ReflTransGen edge anchor v) : f = g := by
  funext v
  exact equal_on_reachable_from_odd_walk two_ne_zero f g agreement closed odd (reachable v)

/-- Opposite shifts on the two color classes of a bipartite observation relation. -/
def signedGauge {V R : Type*} [Neg R] (side : V → Bool) (shift : R) (v : V) : R :=
  if side v then shift else -shift

/-- Cross-part edges have exactly cancelling signed shifts. -/
theorem signed_gauge_cancels {V R : Type*} [AddCommGroup R] (side : V → Bool)
    (shift : R) {a b : V} (different : side a ≠ side b) :
    signedGauge side shift a + signedGauge side shift b = 0 := by
  cases ha : side a <;> cases hb : side b <;> simp_all [signedGauge]

/-- A sign gauge preserves each observed sum on a bipartite relation. -/
theorem bipartite_gauge_preserves {V R : Type*} [AddCommGroup R]
    {edge : V → V → Prop} (side : V → Bool)
    (cross : ∀ a b, edge a b → side a ≠ side b) (f : V → R) (shift : R) :
    ∀ a b, edge a b →
      (f a + signedGauge side shift a) + (f b + signedGauge side shift b) = f a + f b := by
  intro a b observed
  rw [add_add_add_comm, signed_gauge_cancels side shift (cross a b observed), add_zero]

/-- A nonzero gauge changes the latent at every vertex. -/
theorem nonzero_gauge_changes_vertex {V R : Type*} [AddCommGroup R]
    (side : V → Bool) (f : V → R) {shift : R} (nonzero : shift ≠ 0) (v : V) :
    f v + signedGauge side shift v ≠ f v := by
  intro same
  have zero : signedGauge side shift v = 0 :=
    add_left_cancel (same.trans (add_zero (f v)).symm)
  cases hv : side v <;> simp_all [signedGauge]

/-- On a nonempty bipartite relation a nonzero shift is a distinct observation-equivalent latent. -/
theorem bipartite_nonidentifiability {V R : Type*} [AddCommGroup R]
    {edge : V → V → Prop} (side : V → Bool)
    (cross : ∀ a b, edge a b → side a ≠ side b) (witness : V) (f : V → R)
    {shift : R} (nonzero : shift ≠ 0) :
    ∃ g : V → R, g ≠ f ∧ ∀ a b, edge a b → g a + g b = f a + f b := by
  refine ⟨fun v => f v + signedGauge side shift v, ?_, bipartite_gauge_preserves side cross f shift⟩
  intro equal
  exact nonzero_gauge_changes_vertex side f nonzero witness (congrFun equal witness)

/-- Any two-torsion element gives a constant shift invisible to all additive sums. -/
theorem two_torsion_constant_shift_preserves {V R : Type*} [AddCommGroup R]
    (f : V → R) (shift : R) (twice_zero : shift + shift = 0) (a b : V) :
    (f a + shift) + (f b + shift) = f a + f b := by
  rw [add_add_add_comm, twice_zero, add_zero]

/-- A closed odd walk rules out a bipartition, without a symmetry hypothesis. -/
theorem odd_closed_walk_no_bipartition {V : Type*} {edge : V → V → Prop}
    {a : V} {length : ℕ} (closed : Walk edge a a length) (odd : Odd length) :
    ¬ ∃ side : V → Bool, ∀ u v, edge u v → side u ≠ side v := by
  rintro ⟨side, cross⟩
  have agrees : ∀ u v, edge u v → signedGauge side (1 : ℝ) u + signedGauge side (1 : ℝ) v = 0 + 0 := by
    intro u v observed
    rw [signed_gauge_cancels side 1 (cross u v observed), add_zero]
  have equal := odd_closed_walk_anchors (by norm_num : (2 : ℝ) ≠ 0)
    (signedGauge side (1 : ℝ)) (fun _ => 0) agrees closed odd
  have different := nonzero_gauge_changes_vertex side (fun _ => (0 : ℝ))
    (by norm_num : (1 : ℝ) ≠ 0) a
  exact different (by simpa only [zero_add] using equal)

/-- Along a length-indexed walk, edge residuals accumulate as an alternating sum. -/
theorem real_walk_alternating_error_bound {V : Type*} {edge : V → V → Prop}
    (delta : V → ℝ) (epsilon : ℝ)
    (residual : ∀ a b, edge a b → |delta a + delta b| ≤ epsilon)
    {a b : V} {n : ℕ} (walk : Walk edge a b n) :
    |delta a - (-1 : ℝ) ^ n * delta b| ≤ (n : ℝ) * epsilon := by
  induction walk with
  | nil v => simp
  | @cons a b c n first _ tail =>
      have identity : delta a - (-1 : ℝ) ^ (n + 1) * delta c =
          (delta a + delta b) - (delta b - (-1 : ℝ) ^ n * delta c) := by
        rw [pow_succ]
        ring
      rw [identity]
      calc
        |(delta a + delta b) - (delta b - (-1 : ℝ) ^ n * delta c)| ≤
            |delta a + delta b| + |delta b - (-1 : ℝ) ^ n * delta c| := abs_sub _ _
        _ ≤ epsilon + (n : ℝ) * epsilon := add_le_add (residual a b first) tail
        _ = ((n + 1 : ℕ) : ℝ) * epsilon := by rw [Nat.cast_succ]; ring

/-- A length-L odd closed walk bounds its base error by L epsilon divided by two. -/
theorem real_odd_closed_walk_anchor_bound {V : Type*} {edge : V → V → Prop}
    (delta : V → ℝ) (epsilon : ℝ)
    (residual : ∀ a b, edge a b → |delta a + delta b| ≤ epsilon)
    {a : V} {length : ℕ} (closed : Walk edge a a length) (odd : Odd length) :
    |delta a| ≤ (length : ℝ) * epsilon / 2 := by
  have bound := real_walk_alternating_error_bound delta epsilon residual closed
  rw [odd.neg_one_pow, neg_one_mul, sub_neg_eq_add, ← two_mul, abs_mul,
    abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)] at bound
  linarith

/-- The absolute error at the end of an extra walk increases by at most d epsilon. -/
theorem real_walk_endpoint_error_bound {V : Type*} {edge : V → V → Prop}
    (delta : V → ℝ) (epsilon : ℝ)
    (residual : ∀ a b, edge a b → |delta a + delta b| ≤ epsilon)
    {a b : V} {distance : ℕ} (walk : Walk edge a b distance) :
    |delta b| ≤ |delta a| + (distance : ℝ) * epsilon := by
  have bound := real_walk_alternating_error_bound delta epsilon residual walk
  calc
    |delta b| = |(-1 : ℝ) ^ distance * delta b| := by
      rw [abs_mul, abs_neg_one_pow, one_mul]
    _ = |delta a - (delta a - (-1 : ℝ) ^ distance * delta b)| := by rw [sub_sub_cancel]
    _ ≤ |delta a| + |delta a - (-1 : ℝ) ^ distance * delta b| := abs_sub _ _
    _ ≤ |delta a| + (distance : ℝ) * epsilon := add_le_add_left bound _

/-- From an odd closed walk of length L and an outgoing walk of length d. -/
theorem real_error_bound_from_odd_closed_walk {V : Type*} {edge : V → V → Prop}
    (f g : V → ℝ) (epsilon : ℝ)
    (disagreement : ∀ a b, edge a b → |(f a + f b) - (g a + g b)| ≤ epsilon)
    {anchor v : V} {length distance : ℕ} (closed : Walk edge anchor anchor length) (odd : Odd length)
    (walk : Walk edge anchor v distance) :
    |f v - g v| ≤ (length : ℝ) * epsilon / 2 + (distance : ℝ) * epsilon := by
  let delta (w : V) := f w - g w
  have residual : ∀ a b, edge a b → |delta a + delta b| ≤ epsilon := by
    intro a b observed
    simpa only [delta, sub_add_sub_comm] using disagreement a b observed
  exact (real_walk_endpoint_error_bound delta epsilon residual walk).trans
    (add_le_add_right (real_odd_closed_walk_anchor_bound delta epsilon residual closed odd) _)

/-- A directed three-cycle on three distinct vertices. -/
def triangleEdge (a b : Fin 3) : Prop :=
  (a = 0 ∧ b = 1) ∨ (a = 1 ∧ b = 2) ∨ (a = 2 ∧ b = 0)

/-- A loopless triangle saturates the three-halves constant at unit edge tolerance. -/
theorem sharp_loopless_triangle_anchor :
    (∀ v, ¬ triangleEdge v v) ∧ Walk triangleEdge 0 0 3 ∧
    ∃ delta : Fin 3 → ℝ, (∀ a b, triangleEdge a b → |delta a + delta b| ≤ 1) ∧
      |delta 0| = 3 / 2 := by
  refine ⟨?_, ?_, fun v => if v = 0 then 3 / 2 else -1 / 2, ?_, ?_⟩
  · intro v
    fin_cases v <;> unfold triangleEdge <;> decide
  · exact .cons (b := 1) (Or.inl ⟨rfl, rfl⟩)
      (.cons (b := 2) (Or.inr (Or.inl ⟨rfl, rfl⟩))
        (.cons (b := 0) (Or.inr (Or.inr ⟨rfl, rfl⟩)) (.nil 0)))
  · intro a b observed
    have two_ne_zero : (2 : Fin 3) ≠ 0 := by decide
    rcases observed with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · norm_num
    · norm_num [two_ne_zero]
    · norm_num [two_ne_zero]
  · norm_num

/-- The loopless triangle is a concrete self-pair-free uniqueness certificate. -/
theorem loopless_triangle_additive_latents_unique {R : Type*} [Field R]
    (two_ne_zero : (2 : R) ≠ 0) (f g : Fin 3 → R)
    (agreement : ∀ a b, triangleEdge a b → f a + f b = g a + g b) : f = g := by
  refine additive_latents_unique_of_odd_closed_walk two_ne_zero f g agreement
    sharp_loopless_triangle_anchor.2.1 (show Odd (3 : ℕ) from ⟨1, rfl⟩) ?_
  intro v
  have first : triangleEdge 0 1 := Or.inl ⟨rfl, rfl⟩
  have second : triangleEdge 1 2 := Or.inr (Or.inl ⟨rfl, rfl⟩)
  fin_cases v
  · exact .refl
  · exact .single first
  · exact .tail (.single first) second

end KAM.ModularOddWalkIdentifiability
