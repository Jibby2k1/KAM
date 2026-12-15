import Logit
import Segment
namespace Link
variable {n : ℕ}
open Logit
-- Unlike combining probability forecasts, these edits interpolate the scores.
theorem biasLoss (x v : Fin (n+1) → ℝ) (y : Fin (n+1)) (t : ℝ)
    (ht : 0 ≤ t) (hu : t ≤ 1) :
    loss (fun i => x i - t * v i) y ≤
    (1-t)*loss x y + t*loss (fun i => x i-v i) y := by
  have h := lossChord x (fun i => x i-v i) y t ht hu
  have he : (fun i => x i - t * v i) =
      (fun i => (1-t)*x i+t*(x i-v i)) := by funext i; ring
  rw [he]
  exact h
variable {m : ℕ}
noncomputable def avg (x : Fin (m+1) → Fin (n+1) → ℝ)
    (y : Fin (m+1) → Fin (n+1)) :=
    (∑ j, loss (x j) (y j)) * ((m:ℝ)+1)⁻¹
noncomputable def edit (x : Fin (m+1) → Fin (n+1) → ℝ)
    (v : Fin (n+1) → ℝ) (t : ℝ) := fun j i => x j i - t * v i
theorem meanChord (x : Fin (m+1) → Fin (n+1) → ℝ)
    (v : Fin (n+1) → ℝ) (y : Fin (m+1) → Fin (n+1)) (t : ℝ)
    (ht : 0 ≤ t) (hu : t ≤ 1) :
    avg (edit x v t) y ≤ (1-t)*avg x y + t*avg (edit x v 1) y := by
  have a := Finset.sum_le_sum (s := Finset.univ)
    (fun j _ => biasLoss (x j) v (y j) t ht hu)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at a
  have hn : 0 ≤ ((m:ℝ)+1)⁻¹ := inv_nonneg.mpr (by positivity)
  have b := mul_le_mul_of_nonneg_right a hn
  unfold avg edit
  simp only [one_mul]
  rw [add_mul, mul_assoc, mul_assoc] at b
  exact b
theorem halfRetain (x : Fin (m+1) → Fin (n+1) → ℝ)
    (v : Fin (n+1) → ℝ) (y : Fin (m+1) → Fin (n+1)) (initial : ℝ)
    (h : (initial - avg x y)/2 ≤ initial - avg (edit x v 1) y) :
    3/4 * (initial - avg x y) ≤ initial - avg (edit x v (1/2)) y := by
  linarith [meanChord x v y (1/2) (by norm_num) (by norm_num)]
#print axioms biasLoss
#print axioms meanChord
#print axioms halfRetain
end Link
