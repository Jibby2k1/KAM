import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
namespace Factor
open Real
variable {I J : Type} [Fintype I] [Fintype J]
-- A pointwise lower bound makes the finite relative entropy bound immediate.
theorem term (p q : ℝ) (hp : 0 < p) (hq : 0 < q) :
    p - q ≤ p * (log p - log q) := by
  have h := log_le_sub_one_of_pos (div_pos hq hp)
  rw [log_div hq.ne' hp.ne'] at h
  have z := mul_le_mul_of_nonneg_left h hp.le
  rw [mul_sub, mul_sub, mul_div_cancel₀ _ hp.ne'] at z
  linarith

theorem finiteKL (p q : I → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (he : ∑ i, p i = ∑ i, q i) :
    0 ≤ ∑ i, p i * (log (p i) - log (q i)) := by
  have h := Finset.sum_le_sum (s := Finset.univ)
    (fun i _ => term (p i) (q i) (hp i) (hq i))
  rwa [Finset.sum_sub_distrib, he, sub_self] at h

-- At a fixed output, p is its unnormalized mass across the factor grid.
-- r and c are marginal masses, m is the total.
theorem productMass (r : I → ℝ) (c : J → ℝ) (m : ℝ) (hm : 0 < m)
    (hr : ∑ i, r i = m) (hc : ∑ j, c j = m) :
    (∑ i, ∑ j, r i * c j / m) = m := by
  simp_rw [div_eq_mul_inv, ← Finset.sum_mul, ← Finset.mul_sum, hc, ← Finset.sum_mul, hr]
  field_simp

theorem interaction (p : I → J → ℝ) (r : I → ℝ) (c : J → ℝ) (m : ℝ)
    (hp : ∀ i j, 0 < p i j) (hr : ∀ i, 0 < r i) (hc : ∀ j, 0 < c j) (hm : 0 < m)
    (h1 : ∑ i, ∑ j, p i j = m) (h2 : ∑ i, r i = m) (h3 : ∑ j, c j = m) :
    0 ≤ ∑ i, ∑ j, p i j * (log (p i j) + log m - log (r i) - log (c j)) := by
  have h := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
    Finset.sum_le_sum (s := Finset.univ) (fun j _ =>
      term (p i j) (r i * c j / m) (hp i j) (div_pos (mul_pos (hr i) (hc j)) hm)))
  simp_rw [Finset.sum_sub_distrib, h1, productMass r c m hm h2 h3, sub_self] at h
  refine le_trans h (le_of_eq ?_)
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  rw [log_div (mul_pos (hr i) (hc j)).ne' hm.ne', log_mul (hr i).ne' (hc j).ne']
  ring
#print axioms term
#print axioms finiteKL
#print axioms productMass
#print axioms interaction
end Factor
