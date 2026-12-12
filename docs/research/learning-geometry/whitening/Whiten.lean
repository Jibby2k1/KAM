import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic.Ring

/-! Linear transformations of a finite linear query map. No empirical or probabilistic
hypotheses on random samples are asserted. P is a fixed right transform of a row of inputs. -/
namespace Whiten
open Matrix
variable {d k n : Type*} [Fintype d] [DecidableEq d]
variable {R : Type*} [CommRing R]

theorem forecasts_equal (X : Matrix n d R) (P B : Matrix d d R) (U : Matrix d k R)
    (hi : P * B = 1) : (X * P) * (B * U) = X * U := by
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc P, hi, Matrix.one_mul]

theorem moment_correction (P B C : Matrix d d R) (hi : P * B = 1)
    (hw : P.transpose * C * P = 1) : C * (P * P.transpose) = 1 := by
  have h : B.transpose * P.transpose = 1 := by
    rw [← Matrix.transpose_mul, hi, Matrix.transpose_one]
  have h2 : C * P = B.transpose := by
    calc
      _ = (B.transpose * P.transpose) * C * P := by rw [h,Matrix.one_mul]
      _ = B.transpose * (P.transpose * C * P) := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [hw, Matrix.mul_one]
  rw [← Matrix.mul_assoc, h2, h]

theorem gradient_correction (P B C : Matrix d d R) (G : Matrix d k R)
    (hi : P * B = 1) (hw : P.transpose * C * P = 1) :
    C * (P * (P.transpose * G)) = G := by
  rw [← Matrix.mul_assoc P, ← Matrix.mul_assoc C, moment_correction P B C hi hw, Matrix.one_mul]

omit [DecidableEq d] in
theorem score_delta (P : Matrix d d R) (X : Matrix n d R) (D : Matrix d k R) :
    (X * P) * D = X * (P * D) := Matrix.mul_assoc _ _ _

omit [DecidableEq d] in
theorem pullback [Fintype k] (P : Matrix d d R) (G D : Matrix d k R) :
    (∑ i, ∑ j, (P.transpose * G) i j * D i j) =
    (∑ i, ∑ j, G i j * (P * D) i j) := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul]
  conv_lhs =>
    enter [2, i]
    rw [Finset.sum_comm]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro l _
  ring

/- If the conditional key covariance is scalar and the transformed context moment
is identity, the full tensor covariance is scalar on pairs of coordinates. -/
omit [Fintype d] in
theorem product_metric [Fintype n] [DecidableEq k]
    (w : n → R) (X : Matrix n d R) (A : n → Matrix k k R) (c : R)
    (hx : ∀ i j, ∑ u, w u * X u i * X u j = if i = j then 1 else 0)
    (ha : ∀ u a b, A u a b = if a = b then c else 0) (i j : d) (a b : k) :
    ∑ u, w u * X u i * X u j * A u a b = if (i,a) = (j,b) then c else 0 := by
  simp only [ha, ← Finset.sum_mul, hx, Prod.mk.injEq]
  by_cases h : i = j <;> by_cases m : a = b <;> simp [h,m]

/- The common additive constant is the change in log partition function.
The logarithms in the application are of strictly positive probabilities. -/
theorem predictive_movement {ι : Type*} [Fintype ι] (p t q h : ι → ℝ) (z : ℝ)
    (hp : ∑ i, p i = 1) (ht : ∑ i, t i = 1)
    (change : ∀ i, Real.log (q i) = Real.log (p i) + h i - z) :
    ∑ i, t i * (Real.log (p i) - Real.log (q i)) =
    (∑ i, (p i - t i) * h i) + ∑ i, p i * (Real.log (p i) - Real.log (q i)) := by
  have hc (x : ι → ℝ) (hx : ∑ i, x i = 1) :
      ∑ i, x i * (Real.log (p i) - Real.log (q i)) = z - ∑ i, x i * h i := by
    calc
      _ = ∑ i, (x i * z - x i * h i) := by
        apply Finset.sum_congr rfl
        intro i _
        rw [change i]
        ring
      _ = _ := by rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hx, one_mul]
  rw [hc t ht, hc p hp]
  simp only [sub_mul, Finset.sum_sub_distrib]
  ring

#print axioms forecasts_equal
#print axioms moment_correction
#print axioms gradient_correction
#print axioms score_delta
#print axioms pullback
#print axioms product_metric
#print axioms predictive_movement
end Whiten
