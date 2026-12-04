import Mathlib.Algebra.Module.BigOperators
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith

/-!
## A fixed-route value withdrawal

On a fixed selected bank, replace some values by convex interpolations toward
one shared background centroid. The weights and values outside the chosen
source group are held fixed. The exact displacement is a weighted sum of
relative values, hence independent of a common value translation. The final
lemma shows why residual-distance and radial controls leave semantic readout
unconstrained. All statements use real arithmetic before native rounding.
-/

namespace KAM.SharedBackgroundWithdrawal

open scoped BigOperators RealInnerProductSpace

variable {I E : Type*} [AddCommGroup E] [Module ℝ E]

/-- The difference of the weighted edited and initial source reads. -/
theorem withdraw_group (group : Finset I) (prob : I → ℝ) (value : I → E)
    (anchor : E) (scale : ℝ) :
    (∑ i ∈ group, prob i • (value i + scale • (anchor - value i))) -
      (∑ i ∈ group, prob i • value i) =
      scale • ∑ i ∈ group, prob i • (anchor - value i) := by
  rw [Finset.smul_sum]
  simp only [smul_add, Finset.sum_add_distrib, add_sub_cancel_left]
  apply Finset.sum_congr rfl
  intro i _
  rw [← mul_smul, ← mul_smul, mul_comm]

/-- With a common translation to values and anchor, every relative value is
unchanged. -/
theorem source_withdrawal_translation (group : Finset I) (prob : I → ℝ)
    (value : I → E) (anchor common : E) :
    (∑ i ∈ group, prob i • ((anchor + common) - (value i + common))) =
      ∑ i ∈ group, prob i • (anchor - value i) := by
  apply Finset.sum_congr rfl
  intro i _
  have cancel : (anchor + common) - (value i + common) = anchor - value i := by abel
  rw [cancel]

/-- A weighted background centroid translates with the common shift whenever
its mass is nonzero. -/
theorem background_centroid_translation (background : Finset I) (prob : I → ℝ)
    (value : I → E) (common : E) (mass : ℝ)
    (mass_eq : mass = ∑ i ∈ background, prob i) (mass_nonzero : mass ≠ 0) :
    mass⁻¹ • (∑ i ∈ background, prob i • (value i + common)) =
      mass⁻¹ • (∑ i ∈ background, prob i • value i) + common := by
  simp only [smul_add, Finset.sum_add_distrib]
  rw [← Finset.sum_smul, ← mass_eq, ← mul_smul, inv_mul_cancel₀ mass_nonzero, one_smul]

/-- When two groups are disjoint, editing the first leaves the other weighted
read exactly fixed. -/
theorem disjoint_group_read_unchanged [DecidableEq I]
    (edited retained : Finset I) (separate : Disjoint edited retained)
    (prob : I → ℝ) (value change : I → E) :
    (∑ i ∈ retained, prob i • (if i ∈ edited then value i + change i else value i)) =
      ∑ i ∈ retained, prob i • value i := by
  apply Finset.sum_congr rfl
  intro i hi
  rw [if_neg (Finset.disjoint_left.mp separate.symm hi)]

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Exact equality of edit norms and radial components matches the resulting
residual norm. -/
theorem equal_radial_and_size (stock evidence comparison : H)
    (sameNorm : ‖evidence‖ = ‖comparison‖)
    (sameRadial : ⟪stock, evidence⟫ = ⟪stock, comparison⟫) :
    ‖stock + evidence‖ = ‖stock + comparison‖ := by
  have squares : ‖stock + evidence‖ ^ 2 = ‖stock + comparison‖ ^ 2 := by
    rw [norm_add_sq_real, norm_add_sq_real, sameNorm, sameRadial]
  nlinarith [norm_nonneg (stock + evidence), norm_nonneg (stock + comparison)]

/-- Opposite transverse edits match both controls and move a linear payoff in
opposite directions whenever that payoff sees the edit. -/
theorem matched_controls_allow_opposite_payoff (stock transverse : H)
    (payoff : H →ₗ[ℝ] ℝ) (orthogonal : ⟪stock, transverse⟫ = 0)
    (active : payoff transverse ≠ 0) :
    ‖transverse‖ = ‖-transverse‖ ∧
    ⟪stock, transverse⟫ = ⟪stock, -transverse⟫ ∧
    ‖stock + transverse‖ = ‖stock + -transverse‖ ∧
    payoff (stock + transverse) - payoff stock = -(payoff (stock + -transverse) - payoff stock) ∧
    payoff (stock + transverse) ≠ payoff (stock + -transverse) := by
  have norms : ‖transverse‖ = ‖-transverse‖ := (norm_neg transverse).symm
  have radial : ⟪stock, transverse⟫ = ⟪stock, -transverse⟫ := by
    rw [inner_neg_right, orthogonal, neg_zero]
  refine ⟨norms, radial, equal_radial_and_size stock transverse (-transverse) norms radial, ?_, ?_⟩
  · simp only [map_add, map_neg]
    ring
  · intro same
    simp only [map_add, map_neg] at same
    apply active
    linarith

#print axioms withdraw_group
#print axioms source_withdrawal_translation
#print axioms background_centroid_translation
#print axioms disjoint_group_read_unchanged
#print axioms equal_radial_and_size
#print axioms matched_controls_allow_opposite_payoff

end KAM.SharedBackgroundWithdrawal
