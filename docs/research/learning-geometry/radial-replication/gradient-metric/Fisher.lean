import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

noncomputable section
namespace Fisher
open Finset
variable {V I : Type*} [Fintype V] [Fintype I]

def mean (p x : V → ℝ) := ∑ i, p i * x i
def cov (p x y : V → ℝ) := mean p (fun i => x i * y i) - mean p x * mean p y

variable {p : V → ℝ}

theorem centered (h : ∑ i, p i = 1) (x y : V → ℝ) :
    cov p x y = ∑ i, p i * ((x i - mean p x) * (y i - mean p y)) := by
  have eq (i : V) : p i * ((x i - mean p x) * (y i - mean p y)) =
      p i * (x i * y i) - p i * x i * mean p y - p i * y i * mean p x +
      p i * (mean p x * mean p y) := by ring
  simp only [eq, sum_add_distrib, sum_sub_distrib, ← sum_mul, h]
  unfold cov mean
  ring

theorem shift (h : ∑ i, p i = 1) (x y : V → ℝ) (a b : ℝ) :
    cov p (fun i => x i + a) (fun i => y i + b) = cov p x y := by
  have e (z : V → ℝ) (r : ℝ) : mean p (fun i => z i + r) = mean p z + r := by
    simp only [mean, mul_add, sum_add_distrib, ← sum_mul, h, one_mul]
  rw [centered h, centered h, e, e]
  simp only [add_sub_add_right_eq_sub]

theorem nonneg (h : ∑ i, p i = 1) (hp : ∀ i, 0 ≤ p i) (x : V → ℝ) :
    0 ≤ cov p x x := by
  rw [centered h]
  exact sum_nonneg (fun i _ => mul_nonneg (hp i) (mul_self_nonneg _))

theorem zero_iff (h : ∑ i, p i = 1) (hp : ∀ i, 0 < p i) (x : V → ℝ) :
    cov p x x = 0 ↔ ∀ i, x i = mean p x := by
  rw [centered h, sum_eq_zero_iff_of_nonneg
    (fun i _ => mul_nonneg (hp i).le (mul_self_nonneg _))]
  simp [mul_eq_zero, (hp _).ne', sub_eq_zero]

theorem symmetric (p x y : V → ℝ) : cov p x y = cov p y x := by
  unfold cov
  rw [mul_comm (mean p x)]
  simp_rw [mul_comm (x _) (y _)]

theorem linear (p x y z : V → ℝ) (a : ℝ) :
    cov p (fun i => x i - a * y i) z = cov p x z - a * cov p y z := by
  have e (i : V) : p i * ((x i - a * y i)*z i) = p i * (x i*z i) - a*(p i * (y i*z i)) := by ring
  have f (i : V) : p i * (x i - a * y i) = p i * x i - a * (p i * y i) := by ring
  simp only [cov, mean, e, f, sum_sub_distrib, ← mul_sum]
  ring

/- A common coefficient across contexts, after centering separately in each. -/
variable (w : I → ℝ) (P X Y Z : I → V → ℝ)

def metric := ∑ j, w j * cov (P j) (X j) (Y j)
def residual (X Y : I → V → ℝ) (a : ℝ) := fun j i => X j i - a * Y j i

theorem metric_nonneg (hw : ∀ j, 0 ≤ w j) (hp : ∀ j i, 0 ≤ P j i)
    (h : ∀ j, ∑ i, P j i = 1) : 0 ≤ metric w P X X :=
  sum_nonneg (fun j _ => mul_nonneg (hw j) (nonneg (h j) (hp j) (X j)))

theorem sym : metric w P X Y = metric w P Y X :=
  sum_congr rfl (fun j _ => by rw [symmetric (P j) (X j) (Y j)])

theorem lin (a : ℝ) :
    metric w P (residual X Y a) Z = metric w P X Z - a * metric w P Y Z := by
  unfold metric residual
  rw [mul_sum, ← sum_sub_distrib]
  exact sum_congr rfl (fun j _ => by rw [linear]; ring)

theorem orthogonal (h : 0 < metric w P Y Y) :
    metric w P (residual X Y (metric w P X Y / metric w P Y Y)) Y = 0 := by
  rw [lin, div_mul_cancel₀ _ h.ne', sub_self]

theorem energy (h : 0 < metric w P Y Y) :
    let r := residual X Y (metric w P X Y / metric w P Y Y)
    metric w P r r = metric w P X X - (metric w P X Y)^2 / metric w P Y Y := by
  intro r
  have h0 : metric w P r Y = 0 := orthogonal w P X Y h
  have e : metric w P r r = metric w P X r - (metric w P X Y / metric w P Y Y) *
      metric w P Y r := lin w P X Y r _
  rw [e, sym w P Y r, h0, sym w P X r]
  unfold r
  rw [lin, sym w P Y X]
  ring

/- X is the original direction and Y the removed component. -/
theorem pythagoras (h : metric w P (residual X Y 1) Y = 0) :
    metric w P X X = metric w P (residual X Y 1) (residual X Y 1) +
      metric w P Y Y := by
  rw [lin, one_mul, sub_eq_zero] at h
  rw [lin, sym w P X (residual X Y 1), sym w P Y (residual X Y 1),
    lin, lin, sym w P Y X, h]
  ring

end Fisher
end

#print axioms Fisher.centered
#print axioms Fisher.shift
#print axioms Fisher.nonneg
#print axioms Fisher.zero_iff
#print axioms Fisher.symmetric
#print axioms Fisher.linear
#print axioms Fisher.metric_nonneg
#print axioms Fisher.sym
#print axioms Fisher.lin
#print axioms Fisher.orthogonal
#print axioms Fisher.energy
#print axioms Fisher.pythagoras
