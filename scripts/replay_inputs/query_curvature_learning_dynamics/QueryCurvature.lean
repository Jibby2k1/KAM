import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.QueryCurvature

noncomputable def quadratic (a : ℝ) : ℝ := a + a ^ 2 / 2

noncomputable def mixed (score : ℝ → ℝ → ℝ) (u v : ℝ) : ℝ :=
  (score u v - score u (-v) - score (-u) v + score (-u) (-v)) / 4

/-- Adding an even term preserves the entire odd map, at every input size. -/
theorem shared_odd (evenTerm : ℝ → ℝ) (h : ∀ x, evenTerm (-x) = evenTerm x) (a : ℝ) :
    ((a + evenTerm a) - (-a + evenTerm (-a))) / 2 = a := by
  rw [h]
  ring

theorem quadratic_odd (a : ℝ) : (quadratic a - quadratic (-a)) / 2 = a := by
  unfold quadratic
  ring

/-- Nuisance shared across a quartet changes the offset and cancels in the mixed contrast. -/
theorem quadratic_mixed (offset wq wk u v : ℝ) :
    mixed (fun x y => quadratic (offset + wq * x + wk * y)) u v = wq * wk * u * v := by
  unfold mixed quadratic
  ring

theorem quadratic_product_witness (u v : ℝ) :
    (quadratic (u + v) - quadratic (u - v) - quadratic v + quadratic (-v)) / 2 = u * v := by
  unfold quadratic
  ring

theorem mixed_sum {ι : Type*} [Fintype ι] (scores : ι → ℝ → ℝ → ℝ) (u v : ℝ) :
    mixed (fun x y => ∑ i, scores i x y) u v = ∑ i, mixed (scores i) u v := by
  unfold mixed
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  simp only [div_eq_mul_inv, Finset.sum_mul]

/-- The full learned head's mixed contrast comes from a single weighted cross-factor coefficient. -/
theorem quadratic_readout_mixed {ι : Type*} [Fintype ι] (b offset wq wk : ι → ℝ) (u v : ℝ) :
    mixed (fun x y => ∑ i, b i * quadratic (offset i + wq i * x + wk i * y)) u v =
      (∑ i, b i * wq i * wk i) * u * v := by
  rw [mixed_sum, Finset.sum_mul, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  unfold mixed quadratic
  ring

/-- The odd-only affine query with a fixed key cannot strictly resolve all four signs. -/
theorem affine_colocated_no_complete_quartet (c a b u v : ℝ) :
    ¬ (0 < c + a * u + b * v ∧ c + a * u + b * (-v) < 0 ∧
      c + a * (-u) + b * v < 0 ∧ 0 < c + a * (-u) + b * (-v)) := by
  rintro ⟨h₁, h₂, h₃, h₄⟩
  linarith

/-- Putting the second factor in the two keys supplies a product even with an affine query. -/
theorem split_dot_difference (u v : ℝ) : u * v - u * (-v) = 2 * (u * v) := by ring

end KAM.QueryCurvature

#print axioms KAM.QueryCurvature.shared_odd
#print axioms KAM.QueryCurvature.quadratic_odd
#print axioms KAM.QueryCurvature.quadratic_mixed
#print axioms KAM.QueryCurvature.quadratic_product_witness
#print axioms KAM.QueryCurvature.mixed_sum
#print axioms KAM.QueryCurvature.quadratic_readout_mixed
#print axioms KAM.QueryCurvature.affine_colocated_no_complete_quartet
#print axioms KAM.QueryCurvature.split_dot_difference
