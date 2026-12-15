import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace FisherOffset
open Finset
variable {ι : Type} (s : Finset ι) (p x y : ι → ℝ)
noncomputable def ip (u v : ι → ℝ) : ℝ := ∑ i ∈ s, p i * (u i * v i)
theorem expansion (a : ℝ) :
    ip s p (fun i => x i - a * y i) (fun i => x i - a * y i) =
    ip s p x x - 2*a*ip s p x y + a^2*ip s p y y := by
  unfold ip
  rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intros
  ring
theorem orthogonal (a : ℝ) (h : a * ip s p y y = ip s p x y) :
    ip s p (fun i => x i - a * y i) y = 0 := by
  calc
    _ = ip s p x y - a * ip s p y y := by
      unfold ip
      rw [mul_sum, ← sum_sub_distrib]
      apply sum_congr rfl
      intros
      ring
    _ = 0 := by rw [h, sub_self]
theorem best (a b : ℝ) (h : a * ip s p y y = ip s p x y)
    (hp : ∀ i ∈ s, 0 ≤ p i) :
    ip s p (fun i => x i - a * y i) (fun i => x i - a * y i) ≤
    ip s p (fun i => x i - b * y i) (fun i => x i - b * y i) := by
  rw [expansion, expansion, ← h]
  have hy : 0 ≤ ip s p y y :=
    sum_nonneg fun i hi => mul_nonneg (hp i hi) (mul_self_nonneg _)
  linarith [mul_nonneg (sq_nonneg (b-a)) hy]
theorem cancel :
    ip s p (fun i => x i + y i) (fun i => x i + y i) < ip s p x x + ip s p y y ↔
    ip s p x y < 0 := by
  have e := expansion s p x y (-1)
  simp only [neg_one_mul, sub_neg_eq_add] at e
  constructor <;> intro h <;> linarith
end FisherOffset
#print axioms FisherOffset.expansion
#print axioms FisherOffset.orthogonal
#print axioms FisherOffset.best
#print axioms FisherOffset.cancel
