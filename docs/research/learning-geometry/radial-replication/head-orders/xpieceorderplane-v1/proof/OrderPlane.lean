import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Finite identities for four data orders within one initialization. -/
namespace OrderPlane
noncomputable section
abbrev O := Fin 4
abbrev H := Fin 3

def gap (f : O → O → ℝ) :=
  (∑ i, f i i)/4 - (∑ i, ∑ j, if i ≠ j then f i j else 0)/12
def crossGap (x y : O → ℝ) := gap (fun i j => x i * y j)
def pairs (f : O → O → ℝ) :=
  (∑ i, ∑ j, if i < j then f i j else 0)/12
def avg (x : O → ℝ) := (∑ i, x i)/4
def cov (x y : O → ℝ) := avg (fun i => (x i - avg x)*(y i - avg y))

theorem four (x : O → ℝ) : ∑ i, x i = x 0 + x 1 + x 2 + x 3 := by
  rw [show (Finset.univ : Finset O) = {0,1,2,3} by decide]
  simp
  ring

theorem pair_form (x y : O → ℝ) :
    crossGap x y = pairs (fun i j => (x i-x j)*(y i-y j)) := by
  simp only [crossGap, gap, pairs, four]
  simp +decide
  ring

theorem cov_form (x y : O → ℝ) : crossGap x y = 4/3 * cov x y := by
  simp only [crossGap, gap, cov, avg, four]
  simp +decide
  ring

theorem self (x : O → ℝ) :
    crossGap x x = pairs (fun i j => (x i-x j)^2) ∧
    crossGap x x = (∑ i, (x i - avg x)^2)/3 := by
  constructor
  · simp only [pair_form, sq]
  · rw [cov_form]
    unfold cov
    simp only [avg, sq]
    ring

theorem self_nonnegative (x : O → ℝ) : 0 ≤ crossGap x x := by
  rw [(self x).2]
  exact div_nonneg (Finset.sum_nonneg (fun i _ => sq_nonneg _)) (by norm_num)

theorem self_zero (x : O → ℝ) : crossGap x x = 0 ↔ ∀ i, x i = avg x := by
  rw [(self x).2, div_eq_zero_iff]
  have h := Finset.sum_eq_zero_iff_of_nonneg
    (s := Finset.univ) (f := fun i => (x i - avg x)^2) (fun i _ => sq_nonneg _)
  simp [h, sub_eq_zero]

def u (x : H → ℝ) := x 0 - x 1
def v (x : H → ℝ) := x 0 + x 1 - 2 * x 2
def center (x : H → ℝ) (i : H) := x i - (∑ j, x j)/3
def centeredDot (x y : H → ℝ) := ∑ i, center x i * center y i

theorem three (x : H → ℝ) : ∑ i, x i = x 0 + x 1 + x 2 := by
  rw [show (Finset.univ : Finset H) = {0,1,2} by decide]
  simp
  ring

theorem plane (x y : H → ℝ) :
    centeredDot x y = u x * u y / 2 + v x * v y / 6 := by
  simp only [centeredDot, center, three, u, v]
  ring

theorem energy (x : H → ℝ) :
    ∑ i, (center x i)^2 = (u x)^2 / 2 + (v x)^2 / 6 := by
  simpa only [centeredDot, sq] using plane x x

theorem linear_gap (f g : O → O → ℝ) :
    gap (fun i j => f i j/2 + g i j/6) = gap f / 2 + gap g / 6 := by
  simp only [gap, four]
  simp +decide
  ring

theorem plane_gap (x y : O → H → ℝ) :
    gap (fun i j => centeredDot (x i) (y j)) =
      crossGap (u ∘ x) (u ∘ y)/2 + crossGap (v ∘ x) (v ∘ y)/6 := by
  simp only [plane, crossGap, Function.comp_apply]
  exact linear_gap (fun i j => u (x i)*u (y j)) (fun i j => v (x i)*v (y j))

theorem plane_cov (x y : O → H → ℝ) :
    gap (fun i j => centeredDot (x i) (y j)) =
      4/3 * (cov (u ∘ x) (u ∘ y)/2 + cov (v ∘ x) (v ∘ y)/6) := by
  rw [plane_gap, cov_form, cov_form]
  ring

def distSq (x y : H → ℝ) := ∑ i, (center x i - center y i)^2

theorem dist_identity (x y : H → ℝ) :
    distSq x y = centeredDot x x + centeredDot y y - 2 * centeredDot x y := by
  simp only [distSq, centeredDot, three]
  ring

theorem dist_gap (a b : O → ℝ) (f : O → O → ℝ) :
    -gap (fun i j => a i + b j - 2 * f i j) = 2 * gap f := by
  simp only [gap, four]
  simp +decide
  ring

theorem other_minus_own (x y : O → H → ℝ) :
    -gap (fun i j => distSq (x i) (y j)) =
      2 * (crossGap (u ∘ x) (u ∘ y)/2 + crossGap (v ∘ x) (v ∘ y)/6) := by
  simp only [dist_identity]
  rw [← plane_gap]
  exact dist_gap (fun i => centeredDot (x i) (x i))
    (fun i => centeredDot (y i) (y i)) (fun i j => centeredDot (x i) (y j))

theorem common_start (a : H → ℝ) (y : O → H → ℝ) :
    -gap (fun _ j => distSq a (y j)) = 0 := by
  simp only [gap, four]
  simp +decide
  ring

theorem final_gap (y : O → H → ℝ) :
    -gap (fun i j => distSq (y i) (y j)) =
      (∑ i, (u (y i)-avg (u ∘ y))^2)/3 + (∑ i, (v (y i)-avg (v ∘ y))^2)/9 := by
  rw [other_minus_own, (self _).2, (self _).2]
  simp only [Function.comp_apply]
  ring

def innerOrders (x y : O → H → ℝ) :=
  (∑ i, (u (x i) - avg (u ∘ x))*(u (y i) - avg (u ∘ y)))/2 +
  (∑ i, (v (x i) - avg (v ∘ x))*(v (y i) - avg (v ∘ y)))/6

theorem projection_numerator (x y : O → H → ℝ) :
    -gap (fun i j => distSq (x i) (y j)) = (2/3)*innerOrders x y := by
  rw [other_minus_own, cov_form, cov_form]
  simp only [cov, avg, innerOrders, Function.comp_apply]
  ring

theorem relative_progress (x y : O → H → ℝ) (h : 0 < innerOrders y y) :
    (-gap (fun i j => distSq (x i) (y j))) /
    (-gap (fun i j => distSq (y i) (y j))) = innerOrders x y / innerOrders y y ∧
    0 < -gap (fun i j => distSq (y i) (y j)) := by
  rw [projection_numerator, projection_numerator]
  exact ⟨mul_div_mul_left _ _ (by norm_num), mul_pos (by norm_num) h⟩

end
end OrderPlane
#print axioms OrderPlane.projection_numerator
#print axioms OrderPlane.relative_progress
#print axioms OrderPlane.four
#print axioms OrderPlane.pair_form
#print axioms OrderPlane.cov_form
#print axioms OrderPlane.self
#print axioms OrderPlane.self_nonnegative
#print axioms OrderPlane.self_zero
#print axioms OrderPlane.three
#print axioms OrderPlane.plane
#print axioms OrderPlane.energy
#print axioms OrderPlane.linear_gap
#print axioms OrderPlane.plane_gap
#print axioms OrderPlane.plane_cov
#print axioms OrderPlane.dist_identity
#print axioms OrderPlane.dist_gap
#print axioms OrderPlane.other_minus_own
#print axioms OrderPlane.common_start
#print axioms OrderPlane.final_gap
