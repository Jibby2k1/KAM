import KamWitnessRadius
import Mathlib.Tactic.Ring

open scoped RealInnerProductSpace

namespace KamVirtualWitness

variable {E I : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Dominating both correct keys entails dominating every convex combination. -/
theorem above_mix (q a b c : E) {t : ℝ} (t0 : 0 ≤ t) (t1 : t ≤ 1)
    (ha : ⟪q, a⟫ ≤ ⟪q, c⟫) (hb : ⟪q, b⟫ ≤ ⟪q, c⟫) :
    ⟪q, t • a + (1-t) • b⟫ ≤ ⟪q, c⟫ := by
  rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]
  calc
    _ ≤ t*⟪q, c⟫ + (1-t)*⟪q, c⟫ :=
      add_le_add (mul_le_mul_of_nonneg_left ha t0)
        (mul_le_mul_of_nonneg_left hb (sub_nonneg.mpr t1))
    _ = _ := by ring

/-- A virtual witness formed by any convex combination provides a conservative
top-k support bound, even when that witness is not an address in the bank. -/
theorem retained_by_mix [DecidableEq I] (bad chosen : Finset I) (key : I → E)
    (q a b delta : E) (radius : ℝ) (k : ℕ) {t : ℝ}
    (t0 : 0 ≤ t) (t1 : t ≤ 1) (small : ‖delta‖ ≤ radius)
    (count : (bad.filter fun i =>
      ⟪q, (t • a + (1-t) • b) - key i⟫ ≤ radius*‖(t • a + (1-t) • b) - key i‖).card < k)
    (large : k ≤ chosen.card)
    (top : chosen ⊆ bad → ∀ i ∈ chosen,
      ⟪q + delta, a⟫ ≤ ⟪q + delta, key i⟫ ∧ ⟪q + delta, b⟫ ≤ ⟪q + delta, key i⟫) :
    ∃ i ∈ chosen, i ∉ bad := by
  apply KamWitnessRadius.retained_good bad chosen key q (t • a + (1-t) • b) delta radius k
    small count large
  intro subset i hi
  obtain ⟨ha, hb⟩ := top subset i hi
  exact above_mix _ _ _ _ t0 t1 ha hb

#print axioms above_mix
#print axioms retained_by_mix

end KamVirtualWitness
