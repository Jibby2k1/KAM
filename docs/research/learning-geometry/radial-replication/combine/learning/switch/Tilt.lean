import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace Tilt
variable {n : ℕ}

noncomputable def kl (p q : Fin n → ℝ) : ℝ := ∑ i, p i * Real.log (p i / q i)

theorem logratio (p q a c : ℝ) (hp : 0 < p)
    (h : q = p * Real.exp (c-a)) : Real.log (p/q) = a-c := by
  rw [h,Real.log_div hp.ne' (mul_pos hp (Real.exp_pos _)).ne',
    Real.log_mul hp.ne' (Real.exp_pos _).ne',Real.log_exp]
  ring

theorem divergence (p q a : Fin n → ℝ) (c : ℝ)
    (hp : ∀ i, 0 < p i) (h : ∀ i, q i = p i * Real.exp (c-a i))
    (sum : ∑ i, p i = 1) :
    kl p q = (∑ i, p i * a i) - c := by
  unfold kl
  simp_rw [fun i => logratio (p i) (q i) (a i) c (hp i) (h i), mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul,sum,one_mul]

theorem symmetric (p q a : Fin n → ℝ) (c : ℝ)
    (hp : ∀ i, 0 < p i) (h : ∀ i, q i = p i * Real.exp (c-a i))
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1) :
    kl p q + kl q p = (∑ i, p i * a i) - ∑ i, q i * a i := by
  have hq (i) : 0 < q i := by rw [h]; exact mul_pos (hp i) (Real.exp_pos _)
  have rev (i) : p i = q i * Real.exp (-c-(-a i)) := by
    rw [h i,mul_assoc,← Real.exp_add,show c-a i+(-c- -a i)=0 by ring,Real.exp_zero,mul_one]
  rw [divergence p q a c hp h sp,divergence q p (fun i => -a i) (-c) hq rev sq]
  simp only [mul_neg,Finset.sum_neg_distrib]
  ring

#print axioms logratio
#print axioms divergence
#print axioms symmetric
end Tilt

namespace Tilt
variable {n : ℕ}
theorem nonneg (p q : Fin n → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1) : 0 ≤ kl p q := by
  have t (i) : p i - q i ≤ p i * Real.log (p i / q i) := by
    have v := Real.log_le_sub_one_of_pos (div_pos (hq i) (hp i))
    have u := mul_le_mul_of_nonneg_left v (hp i).le
    rw [Real.log_div (hq i).ne' (hp i).ne',mul_sub (p i) (q i / p i) 1,
      mul_div_cancel₀ (q i) (hp i).ne'] at u
    rw [Real.log_div (hp i).ne' (hq i).ne']
    linarith
  have k := Finset.sum_le_sum (s := Finset.univ) (fun i _ => t i)
  rw [Finset.sum_sub_distrib,sp,sq,sub_self] at k
  exact k

theorem decreases (p q a : Fin n → ℝ) (c : ℝ)
    (hp : ∀ i, 0 < p i) (h : ∀ i, q i = p i * Real.exp (c-a i))
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1) :
    (∑ i, q i * a i) ≤ ∑ i, p i * a i := by
  have hq (i) : 0 < q i := by rw [h]; exact mul_pos (hp i) (Real.exp_pos _)
  exact sub_nonneg.mp ((symmetric p q a c hp h sp sq) ▸
    (add_nonneg (nonneg p q hp hq sp sq) (nonneg q p hq hp sq sp) : 0 ≤ kl p q + kl q p))
#print axioms nonneg
#print axioms decreases
end Tilt
