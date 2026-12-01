import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Field.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring

namespace KAM.ModularAdditionSpectrum

open scoped BigOperators

variable {G R : Type*} [AddCommGroup G] [Fintype G] [Field R]

/-- Sum over the full operand grid with one additive character per operand. -/
def coefficient (f : G → G → R) (u v : G → R) : R :=
  ∑ pair : G × G, f pair.1 pair.2 * u pair.1 * v pair.2

private def oppositeShift (t : G) : G × G ≃ G × G where
  toFun p := (p.1 + t, p.2 - t)
  invFun p := (p.1 - t, p.2 + t)
  left_inv p := by simp
  right_inv p := by simp

omit [Fintype G] [Field R] in
/-- Functions of the operand sum are invariant under opposite shifts, and conversely. -/
theorem sum_rule_iff_opposite_shift (f : G → G → R) :
    (∃ g : G → R, ∀ a b, f a b = g (a + b)) ↔
      ∀ a b t, f (a + t) (b - t) = f a b := by
  constructor
  · rintro ⟨g, h⟩ a b t
    rw [h, h]
    congr 1
    abel
  · intro h
    refine ⟨fun z => f z 0, fun a b => ?_⟩
    simpa using (h a b b).symm

/-- Opposite shifts multiply the pair coefficient by the relative character phase. -/
theorem opposite_shift_coefficient (f : G → G → R) (u v : G → R)
    (hu : ∀ a b, u (a + b) = u a * u b) (hv : ∀ a b, v (a + b) = v a * v b)
    (hf : ∀ a b t, f (a + t) (b - t) = f a b) (t : G) :
    coefficient f u v = coefficient f u v * (u t * v (-t)) := by
  unfold coefficient
  rw [Finset.sum_mul]
  calc
    _ = ∑ p : G × G, f (p.1 + t) (p.2 - t) * u (p.1 + t) * v (p.2 - t) := by
      exact (Equiv.sum_comp (oppositeShift t) (fun p => f p.1 p.2 * u p.1 * v p.2)).symm
    _ = _ := by
      congr 1
      funext p
      rw [hf, hu, sub_eq_add_neg, hv]
      ring

/-- Distinct operand characters give zero coefficient for a function of the sum. -/
theorem sum_rule_coefficient_zero (g : G → R) (u v : G → R)
    (hu : ∀ a b, u (a + b) = u a * u b) (hv : ∀ a b, v (a + b) = v a * v b)
    (hv0 : v 0 = 1) {t : G} (distinct : u t ≠ v t) :
    coefficient (fun a b => g (a + b)) u v = 0 := by
  suffices factor : u t * v (-t) ≠ 1 by
    have h :=
      opposite_shift_coefficient (fun a b => g (a + b)) u v hu hv
        ((sum_rule_iff_opposite_shift _).mp ⟨g, fun _ _ => rfl⟩) t
    have hz : coefficient (fun a b => g (a + b)) u v * (u t * v (-t) - 1) = 0 := by
      rw [mul_sub, mul_one, ← h, sub_self]
    exact (mul_eq_zero.mp hz).resolve_right (sub_ne_zero.mpr factor)
  have inverse : v (-t) * v t = 1 := by
    rw [← hv, neg_add_cancel, hv0]
  intro h
  apply distinct
  calc
    u t = u t * (v (-t) * v t) := by rw [inverse, mul_one]
    _ = (u t * v (-t)) * v t := (mul_assoc _ _ _).symm
    _ = v t := by rw [h, one_mul]

private def sumCoordinate : G × G ≃ G × G where
  toFun p := (p.1 + p.2, p.2)
  invFun p := (p.1 - p.2, p.2)
  left_inv p := by simp
  right_inv p := by simp

/-- The diagonal coefficient is the one-dimensional sum coefficient times the group size. -/
theorem sum_rule_diagonal_coefficient (g u : G → R)
    (hu : ∀ a b, u (a + b) = u a * u b) :
    coefficient (fun a b => g (a + b)) u u =
      (Fintype.card G : R) * ∑ s, g s * u s := by
  unfold coefficient
  calc
    _ = ∑ p : G × G, g (p.1 + p.2) * u (p.1 + p.2) := by
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [hu, mul_assoc]
    _ = ∑ p : G × G, g p.1 * u p.1 :=
      Equiv.sum_comp sumCoordinate (fun p => g p.1 * u p.1)
    _ = _ := by
      rw [Fintype.sum_prod_type]
      simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← Finset.mul_sum]

end KAM.ModularAdditionSpectrum
