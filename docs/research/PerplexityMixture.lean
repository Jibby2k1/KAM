import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith

/-!
The parameters are the two domains' average KAM-minus-control log losses.
The pooled average log loss uses the fraction of scored targets in each domain.
-/

namespace KAM.PerplexityMixture

def pooledDifference (first second share : ℝ) : ℝ :=
  share * first + (1 - share) * second

theorem crossover_interior (first second : ℝ) (low : first < 0) (high : 0 < second) :
    0 < second / (second - first) ∧ second / (second - first) < 1 := by
  have positive : 0 < second - first := sub_pos.mpr (low.trans high)
  refine ⟨div_pos high positive, (div_lt_iff₀ positive).mpr ?_⟩
  linarith

/-- A favorable first domain outweighs the second exactly beyond this share. -/
theorem negative_iff_above_crossover (first second share : ℝ)
    (low : first < 0) (high : 0 < second) :
    pooledDifference first second share < 0 ↔ second / (second - first) < share := by
  have positive : 0 < second - first := sub_pos.mpr (low.trans high)
  rw [div_lt_iff₀ positive]
  unfold pooledDifference
  constructor <;> intro h <;> nlinarith

/-- Perplexity compares by the same threshold because the exponential is increasing. -/
theorem perplexity_ratio_lt_one_iff (first second share : ℝ)
    (low : first < 0) (high : 0 < second) :
    Real.exp (pooledDifference first second share) < 1 ↔ second / (second - first) < share := by
  rw [← Real.exp_zero, Real.exp_lt_exp, negative_iff_above_crossover first second share low high]

end KAM.PerplexityMixture
