import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace TrajectoryConnectivity

open Relation

def Near {α : Type*} (d : α → α → ℝ) (r : ℝ) (a b : α) : Prop := d a b ≤ r

def AllReach {α : Type*} (d : α → α → ℝ) (r : ℝ) : Prop :=
  ∀ a b, ReflTransGen (Near d r) a b

def Left {α β : Type*} : α ⊕ β → Bool := Sum.elim (fun _ => true) (fun _ => false)

def Pure {α β : Type*} (d : (α ⊕ β) → (α ⊕ β) → ℝ) (r : ℝ) : Prop :=
  AllReach (fun a b : α => d (.inl a) (.inl b)) r ∧
  AllReach (fun a b : β => d (.inr a) (.inr b)) r ∧
  ∀ (a : α) (b : β), ¬ReflTransGen (Near d r) (Sum.inl a) (Sum.inr b)

theorem label_along_path {α β : Type*} {d : (α ⊕ β) → (α ⊕ β) → ℝ} {r : ℝ}
    (edge : ∀ a b, Near d r a b → Left a = Left b) {a b : α ⊕ β}
    (path : ReflTransGen (Near d r) a b) :
    Left a = Left b := by
  induction path with
  | refl => rfl
  | tail _ step ih =>
    exact ih.trans (edge _ _ step)

theorem exact_pure_window {α β : Type*} (d : (α ⊕ β) → (α ⊕ β) → ℝ)
    (symm : ∀ a b, d a b = d b a) (left right cross : ℝ)
    (leftThreshold : ∀ r, AllReach (fun a b : α => d (.inl a) (.inl b)) r ↔ left ≤ r)
    (rightThreshold : ∀ r, AllReach (fun a b : β => d (.inr a) (.inr b)) r ↔ right ≤ r)
    (crossLower : ∀ (a : α) (b : β), cross ≤ d (.inl a) (.inr b))
    (crossAttained : ∃ (a : α) (b : β), d (.inl a) (.inr b) = cross) (r : ℝ) :
    Pure d r ↔ max left right ≤ r ∧ r < cross := by
  constructor
  · rintro ⟨ha, hb, pure⟩
    refine ⟨max_le ((leftThreshold r).mp ha) ((rightThreshold r).mp hb), ?_⟩
    obtain ⟨a, b, h⟩ := crossAttained
    by_contra! bad
    apply pure a b
    apply ReflTransGen.single
    exact h.le.trans bad
  · rintro ⟨inside, before⟩
    refine ⟨(leftThreshold r).mpr ((max_le_iff.mp inside).1),
      (rightThreshold r).mpr ((max_le_iff.mp inside).2), ?_⟩
    intro a b path
    have same : ∀ x y, Near d r x y → Left x = Left y := by
      intro x y h
      cases x with
      | inl a =>
        cases y with
        | inl b => rfl
        | inr b => exact (not_le_of_gt (before.trans_le (crossLower a b)) h).elim
      | inr b =>
        cases y with
        | inl a =>
          have h' : d (.inl a) (.inr b) ≤ r := (symm _ _).le.trans h
          exact (not_le_of_gt (before.trans_le (crossLower a b)) h').elim
        | inr a => rfl
    have impossible := label_along_path same path
    change true = false at impossible
    contradiction

theorem connection_threshold_stability {α : Type*} (d e : α → α → ℝ) (u v error : ℝ)
    (first : ∀ r, AllReach d r ↔ u ≤ r) (second : ∀ r, AllReach e r ↔ v ≤ r)
    (close : ∀ a b, |d a b - e a b| ≤ error) :
    |u - v| ≤ error := by
  apply abs_le.mpr
  have firstToSecond : v ≤ u + error := by
    apply (second (u + error)).mp
    intro a b
    apply ReflTransGen.mono _ ((first u).mpr le_rfl a b)
    intro x y h
    change e x y ≤ u + error
    have lo := (abs_le.mp (close x y)).1
    change d x y ≤ u at h
    linarith
  have secondToFirst : u ≤ v + error := by
    apply (first (v + error)).mp
    intro a b
    apply ReflTransGen.mono _ ((second v).mpr le_rfl a b)
    intro x y h
    change d x y ≤ v + error
    have hi := (abs_le.mp (close x y)).2
    change e x y ≤ v at h
    linarith
  exact ⟨by linarith, by linarith⟩

theorem minimum_stability {α β : Type*} (d e : α → β → ℝ) (u v error : ℝ)
    (lowerU : ∀ a b, u ≤ d a b) (lowerV : ∀ a b, v ≤ e a b)
    (equalU : ∃ a b, d a b = u) (equalV : ∃ a b, e a b = v)
    (close : ∀ a b, |d a b - e a b| ≤ error) :
    |u - v| ≤ error := by
  obtain ⟨a, b, hd⟩ := equalU
  obtain ⟨c, f, he⟩ := equalV
  have lo := (abs_le.mp (close a b)).1
  have hi := (abs_le.mp (close c f)).2
  have vu := lowerV a b
  have uv := lowerU c f
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem gap_stability (a b c a' b' c' error : ℝ)
    (ha : |a - a'| ≤ error) (hb : |b - b'| ≤ error) (hc : |c - c'| ≤ error) :
    |(c - max a b) - (c' - max a' b')| ≤ 2 * error := by
  have hab : max a b ≤ max a' b' + error := by
    apply max_le
    · have hi := (abs_le.mp ha).2
      have ge := le_max_left a' b'
      linarith
    · have hi := (abs_le.mp hb).2
      have ge := le_max_right a' b'
      linarith
  have hba : max a' b' ≤ max a b + error := by
    apply max_le
    · have lo := (abs_le.mp ha).1
      have ge := le_max_left a b
      linarith
    · have lo := (abs_le.mp hb).1
      have ge := le_max_right a b
      linarith
  obtain ⟨lo, hi⟩ := abs_le.mp hc
  exact abs_le.mpr ⟨by linarith, by linarith⟩

#print axioms label_along_path
#print axioms exact_pure_window
#print axioms connection_threshold_stability
#print axioms minimum_stability
#print axioms gap_stability

end TrajectoryConnectivity
