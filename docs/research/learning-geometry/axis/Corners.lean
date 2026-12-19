import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

open Finset
noncomputable section
namespace Axis
variable {D I : Type*} [Fintype D]

def mean (s : Finset I) (x : I → ℝ) := (∑ i ∈ s, x i) / (s.card : ℝ)
def center (s : Finset I) (X : I → D → ℝ) (j : D) := mean s (fun i => X i j)
def dot (w x : D → ℝ) := ∑ j, w j * x j
def times (a : ℝ) (x : D → ℝ) (j : D) := a * x j
def logit (w : D → ℝ) (b : ℝ) (x : D → ℝ) := b + dot w x

theorem dot_add (w x y : D → ℝ) : dot w (x+y) = dot w x + dot w y := by
  simp [dot, mul_add, sum_add_distrib]

theorem dot_sub (w x y : D → ℝ) : dot w (x-y) = dot w x - dot w y := by
  simp [dot, mul_sub, sum_sub_distrib]

theorem dot_times (w x : D → ℝ) (t : ℝ) : dot w (times t x) = t * dot w x := by
  simp only [dot, times, mul_sum]
  exact sum_congr rfl fun _ _ => by ring

theorem symmetric (x y : D → ℝ) : dot x y = dot y x := by
  exact sum_congr rfl fun _ _ => mul_comm _ _

/-- A learned gain and bias followed by one vocabulary row remain affine. -/
theorem fold_affine (w g b z : D → ℝ) (k : ℝ) :
    logit w k (fun j => g j * z j + b j) =
      logit (fun j => w j * g j) (k + dot w b) z := by
  simp only [logit, dot, mul_add, ← mul_assoc, sum_add_distrib]
  ring

theorem offset (w z d : D → ℝ) (b : ℝ) :
    logit w b (z+d) - logit w b z = dot w d := by
  rw [logit, logit, dot_add]
  ring

/-- The interaction vanishes before softmax for every pair of simultaneous edits. -/
theorem corners (w z a b : D → ℝ) (k : ℝ) :
    logit w k (z+a+b) - logit w k (z+a) - logit w k (z+b) + logit w k z = 0 := by
  simp only [logit, dot_add]
  ring

def perp (v z : D → ℝ) := z - times (dot v z) v
def stretch (v z : D → ℝ) (t : ℝ) := times t (perp v z)
def angular (v z : D → ℝ) (t : ℝ) := perp v z + stretch v z t
def A (v z : D → ℝ) (m : ℝ) := times (m - dot v z) v
def B (v z r : D → ℝ) (t : ℝ) := stretch v z t - r
def delta (v r : D → ℝ) (m : ℝ) := times m v - r

theorem project (v z : D → ℝ) (hv : dot v v = 1) : dot v (perp v z) = 0 := by
  rw [perp, dot_sub, dot_times, hv, mul_one, sub_self]

theorem stretch_perp (v z : D → ℝ) (hv : dot v v = 1) (t : ℝ) :
    dot v (stretch v z t) = 0 := by
  rw [stretch, dot_times, project v z hv, mul_zero]

theorem fix_coordinate (v z : D → ℝ) (hv : dot v v = 1) (m : ℝ) :
    dot v (z + A v z m) = m := by
  rw [A, dot_add, dot_times, hv]
  ring

theorem split (v z r : D → ℝ) (m t : ℝ) :
    z + A v z m + B v z r t = angular v z t + delta v r m := by
  funext j
  simp only [A, B, angular, delta, perp, times, Pi.add_apply, Pi.sub_apply]
  ring

theorem last_token (v z w : D → ℝ) (m u k : ℝ) :
    logit w k (z + A v z m) - logit w k (z + A v z u) = (m-u)*dot w v := by
  simp only [A, logit, dot_add, dot_times]
  ring

theorem restoration (v z r w : D → ℝ) (m t k : ℝ) :
    logit w k (z + A v z m + B v z r t) - logit w k (angular v z t) =
      m * dot w v - dot w r := by
  rw [split, offset, delta, dot_sub, dot_times]

theorem restored_offset (v : D → ℝ) (X : I → D → ℝ) (T : I → ℝ) (s : Finset I) :
    center s (fun i => X i - angular v (X i) (T i)) =
      delta v (center s (fun i => stretch v (X i) (T i)))
        (mean s (fun i => dot v (X i))) := by
  funext j
  have step (i : I) :
      (X i - angular v (X i) (T i)) j = dot v (X i) * v j - stretch v (X i) (T i) j := by
    simp only [angular, perp, times, Pi.add_apply, Pi.sub_apply]
    ring
  simp only [center, mean, step, delta, times, Pi.sub_apply, sum_sub_distrib, ← sum_mul]
  ring

theorem dot_center (v : D → ℝ) (X : I → D → ℝ) (s : Finset I) :
    dot v (center s X) = mean s (fun i => dot v (X i)) := by
  simp only [dot, center, mean, ← mul_div_assoc, mul_sum]
  simp only [div_eq_mul_inv, ← sum_mul]
  rw [sum_comm]

theorem fit_perp (v : D → ℝ) (hv : dot v v = 1) (X : I → D → ℝ)
    (T : I → ℝ) (s : Finset I) :
    dot v (center s (fun i => stretch v (X i) (T i))) = 0 := by
  rw [dot_center]
  simp [mean, stretch_perp v _ hv]

theorem orthogonal (v z r : D → ℝ) (hv : dot v v = 1) (hr : dot v r = 0) (m t : ℝ) :
    dot (A v z m) (B v z r t) = 0 := by
  rw [symmetric, A, dot_times, symmetric (B v z r t) v, B, dot_sub, stretch_perp v z hv, hr, sub_zero, mul_zero]

theorem energy (v z r : D → ℝ) (hv : dot v v = 1) (hr : dot v r = 0) (m t : ℝ) :
    dot (A v z m + B v z r t) (A v z m + B v z r t) =
      (m-dot v z)^2 + dot (B v z r t) (B v z r t) := by
  have e := orthogonal v z r hv hr m t
  rw [dot_add, symmetric (A v z m + B v z r t) (A v z m), dot_add,
      symmetric (A v z m + B v z r t) (B v z r t), dot_add, symmetric (B v z r t) (A v z m), e]
  rw [A, dot_times, symmetric (times _ v) v, dot_times, hv]
  ring

end Axis
#print axioms Axis.dot_add
#print axioms Axis.dot_sub
#print axioms Axis.dot_times
#print axioms Axis.symmetric
#print axioms Axis.fold_affine
#print axioms Axis.offset
#print axioms Axis.corners
#print axioms Axis.project
#print axioms Axis.stretch_perp
#print axioms Axis.fix_coordinate
#print axioms Axis.split
#print axioms Axis.last_token
#print axioms Axis.restoration
#print axioms Axis.restored_offset
#print axioms Axis.dot_center
#print axioms Axis.fit_perp
#print axioms Axis.orthogonal
#print axioms Axis.energy
