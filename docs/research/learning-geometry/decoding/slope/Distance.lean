import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Data.Fintype.BigOperators

noncomputable section
namespace Broad
open Finset
variable {X F : Type} [Fintype X] [Fintype F]

def mass (v : X → ℝ) := ∑ x, v x
def pair (v : X → ℝ) (k : X → X → ℝ) := ∑ x, ∑ y, v x * v y * k x y
def distance (φ : X → F → ℝ) (x y : X) := ∑ f, (φ x f - φ y f) ^ 2
def moment (v : X → ℝ) (φ : X → F → ℝ) (f : F) := ∑ x, v x * φ x f
def energy (v : X → ℝ) (φ : X → F → ℝ) := ∑ f, moment v φ f ^ 2

theorem factor (v a b : X → ℝ) :
    pair v (fun x y => a x * b y) = (∑ x, v x * a x) * (∑ y, v y * b y) := by
  rw [pair, sum_mul]
  apply sum_congr rfl
  intro x _
  rw [mul_sum]
  apply sum_congr rfl
  intro y _
  ring

theorem pair_constant (v : X → ℝ) : pair v (fun _ _ => 1) = mass v ^ 2 := by
  simpa [mass, sq] using factor v (fun _ => 1) (fun _ => 1)

theorem one_coordinate (v a : X → ℝ) :
    pair v (fun x y => (a x - a y) ^ 2) =
    2 * mass v * (∑ x, v x * a x ^ 2) - 2 * (∑ x, v x * a x) ^ 2 := by
  calc
    _ = pair v (fun x _ => a x ^ 2 * 1) + pair v (fun _ y => 1 * a y ^ 2) -
          2 * pair v (fun x y => a x * a y) := by
      simp only [pair, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
      apply sum_congr rfl
      intro x _
      apply sum_congr rfl
      intro y _
      ring
    _ = _ := by
      rw [factor v (fun x => a x ^ 2) (fun _ => 1),
          factor v (fun _ => 1) (fun x => a x ^ 2), factor]
      simp only [mass, mul_one]
      ring

theorem exchange (v : X → ℝ) (φ : X → F → ℝ) :
    pair v (distance φ) = ∑ f, pair v (fun x y => (φ x f - φ y f) ^ 2) := by
  simp only [pair, distance, mul_sum]
  rw [sum_comm (s := (univ : Finset F)) (t := (univ : Finset X))]
  apply sum_congr rfl
  intro x _
  rw [sum_comm (s := (univ : Finset F)) (t := (univ : Finset X))]

theorem full_distance (v : X → ℝ) (φ : X → F → ℝ) :
    pair v (distance φ) =
      2 * mass v * (∑ f, ∑ x, v x * φ x f ^ 2) - 2 * energy v φ := by
  rw [exchange, energy, mul_sum, mul_sum, ← sum_sub_distrib]
  exact sum_congr rfl fun f _ => one_coordinate v (fun x => φ x f)

theorem centered_distance (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) :
    pair (w * m) (distance φ) = -2 * energy (w * m) φ := by
  have hz : mass (w * m) = 0 := hc
  rw [full_distance, hz]
  ring

theorem energy_zero (v : X → ℝ) (φ : X → F → ℝ) :
    energy v φ = 0 ↔ ∀ f, moment v φ f = 0 := by
  rw [energy, sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)]
  simp

#print axioms factor
#print axioms pair_constant
#print axioms one_coordinate
#print axioms exchange
#print axioms full_distance
#print axioms centered_distance
#print axioms energy_zero

end Broad
