import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Tactic.Linarith

/-!
## Evidence loss across several positive spans

`mass i` is the probability-weighted fraction of the tokens in evidence span
`i` that one retrieval draw would cover. The weights describe the desired
importance of the spans and sum to one for the Jensen comparisons.
-/

namespace KAM.SpanBalance

open scoped BigOperators

def meanMass {I : Type*} (spans : Finset I) (weight mass : I → ℝ) : ℝ :=
  ∑ i ∈ spans, weight i * mass i

noncomputable def pooledLoss {I : Type*} (spans : Finset I) (weight mass : I → ℝ) : ℝ :=
  -Real.log (meanMass spans weight mass)

noncomputable def balancedLoss {I : Type*} (spans : Finset I) (weight mass : I → ℝ) : ℝ :=
  -(∑ i ∈ spans, weight i * Real.log (mass i))

/-- The same read distribution pays at least the pooled loss if each span
    has its own log loss. -/
theorem pooled_loss_le_balanced {I : Type*} (spans : Finset I) (weight mass : I → ℝ)
    (nonneg : ∀ i ∈ spans, 0 ≤ weight i) (normalized : ∑ i ∈ spans, weight i = 1)
    (positive : ∀ i ∈ spans, 0 < mass i) :
    pooledLoss spans weight mass ≤ balancedLoss spans weight mass := by
  have h := strictConcaveOn_log_Ioi.concaveOn.le_map_sum nonneg normalized
    (fun i hi => show mass i ∈ Set.Ioi (0 : ℝ) from positive i hi)
  exact neg_le_neg (by simpa only [meanMass, smul_eq_mul] using h)

/-- With positive span weights, the loss difference vanishes exactly when
    every span has the same captured mass. -/
theorem equal_loss_iff_equal_span_mass {I : Type*} (spans : Finset I) (weight mass : I → ℝ)
    (nonzero : ∀ i ∈ spans, 0 < weight i) (normalized : ∑ i ∈ spans, weight i = 1)
    (positive : ∀ i ∈ spans, 0 < mass i) :
    pooledLoss spans weight mass = balancedLoss spans weight mass ↔
      ∀ i ∈ spans, mass i = meanMass spans weight mass := by
  have h := strictConcaveOn_log_Ioi.map_sum_eq_iff nonzero normalized
    (fun i hi => show mass i ∈ Set.Ioi (0 : ℝ) from positive i hi)
  simpa only [pooledLoss, balancedLoss, meanMass, neg_inj, smul_eq_mul] using h

/-- An unequal span allocation incurs a strict extra loss. -/
theorem imbalanced_span_has_strict_penalty {I : Type*} (spans : Finset I) (weight mass : I → ℝ)
    (nonzero : ∀ i ∈ spans, 0 < weight i) (normalized : ∑ i ∈ spans, weight i = 1)
    (positive : ∀ i ∈ spans, 0 < mass i) (j : I) (member : j ∈ spans)
    (unequal : mass j ≠ meanMass spans weight mass) :
    pooledLoss spans weight mass < balancedLoss spans weight mass := by
  refine lt_of_le_of_ne (pooled_loss_le_balanced spans weight mass (fun i hi => (nonzero i hi).le)
    normalized positive) ?_
  intro h
  exact unequal ((equal_loss_iff_equal_span_mass spans weight mass nonzero normalized positive).mp h j member)

/-- A bound on balanced loss bounds the smallest sufficiently weighted span
    from below. This statement is about the soft retrieval distribution. -/
theorem balanced_loss_span_floor {I : Type*} (spans : Finset I) (weight mass : I → ℝ)
    (nonneg : ∀ i ∈ spans, 0 ≤ weight i) (bounded : ∀ i ∈ spans, 0 < mass i ∧ mass i ≤ 1)
    {j : I} (member : j ∈ spans) (wp : 0 < weight j) :
    Real.exp (-(balancedLoss spans weight mass / weight j)) ≤ mass j := by
  have logs : ∀ i ∈ spans, 0 ≤ -(weight i * Real.log (mass i)) := by
    intro i hi
    exact neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos (nonneg i hi)
      (Real.log_nonpos (bounded i hi).1.le (bounded i hi).2))
  have one : -(weight j * Real.log (mass j)) ≤ balancedLoss spans weight mass := by
    unfold balancedLoss
    rw [← Finset.sum_neg_distrib]
    exact Finset.single_le_sum logs member
  have neglog : -Real.log (mass j) ≤ balancedLoss spans weight mass / weight j := by
    apply (le_div_iff₀ wp).mpr
    nlinarith [one]
  calc
    _ ≤ Real.exp (Real.log (mass j)) := Real.exp_le_exp.mpr (by linarith)
    _ = _ := Real.exp_log (bounded j member).1

end KAM.SpanBalance
