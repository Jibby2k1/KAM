import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Lean.Elab.Tactic.Omega

open scoped BigOperators

namespace PositionMask

noncomputable def readWeighted {ι : Type*} (visible : Finset ι) (w v : ι → ℝ) : ℝ :=
  (∑ i ∈ visible, w i * v i) / (∑ i ∈ visible, w i)

/-- An attention coordinate only uses the scores and values of visible keys.
Removed keys cannot affect this normalized read in exact arithmetic. -/
theorem visible_read_eq {ι : Type*} (visible : Finset ι) (p q v u : ι → ℝ)
    (hp : ∀ i ∈ visible, p i = q i)
    (hv : ∀ i ∈ visible, v i = u i) :
    readWeighted visible p v = readWeighted visible q u := by
  unfold readWeighted
  have numerator : (∑ i ∈ visible, p i * v i) = ∑ i ∈ visible, q i * u i := by
    apply Finset.sum_congr rfl
    intro i hi
    rw [hp i hi, hv i hi]
  have denominator : (∑ i ∈ visible, p i) = ∑ i ∈ visible, q i :=
    Finset.sum_congr rfl hp
  rw [numerator, denominator]

/-- If each layer commutes with restricting to the visible coordinates,
then the full stack commutes with the restriction. -/
theorem layer_stack_restriction {Layer Full Crop : Type*}
    (layers : List Layer) (fullStep : Full → Layer → Full)
    (cropStep : Crop → Layer → Crop) (crop : Full → Crop) (state : Full)
    (commute : ∀ s k, crop (fullStep s k) = cropStep (crop s) k) :
    crop (layers.foldl fullStep state) = layers.foldl cropStep (crop state) := by
  induction layers generalizing state with
  | nil => rfl
  | cons key rest IH =>
    simp only [List.foldl_cons]
    rw [IH, commute]

/-- A possible path from an earlier token through layers of causal local
attention, where each individual edge has distance at most r. -/
inductive LocalPath (r : ℕ) : ℕ → ℕ → ℕ → Prop
  | same (start : ℕ) : LocalPath r 0 start start
  | step {n start src dst : ℕ} : LocalPath r n start src →
      src ≤ dst → dst ≤ src + r → LocalPath r (n+1) start dst

/-- A per-layer local mask does not set the total potential receptive field
to one layer's window. The path-length bound grows with depth. -/
theorem path_distance_bound {r n start target : ℕ} (h : LocalPath r n start target) :
    start ≤ target ∧ target ≤ start+n*r := by
  induction h with
  | same start => simp
  | step prior h₁ h₂ ih =>
    rw [Nat.add_mul, Nat.one_mul]
    omega

/-- The path length can reach the bound if every edge of maximal length is allowed. -/
theorem path_distance_sharp (r n start : ℕ) :
    LocalPath r n start (start+n*r) := by
  induction n with
  | zero => simpa using LocalPath.same (r:=r) start
  | succ n h =>
    rw [Nat.add_mul, Nat.one_mul, ← Nat.add_assoc]
    exact LocalPath.step h (Nat.le_add_right _ _) (le_refl _)

end PositionMask

#print axioms PositionMask.visible_read_eq
#print axioms PositionMask.layer_stack_restriction

#print axioms PositionMask.path_distance_bound
#print axioms PositionMask.path_distance_sharp
