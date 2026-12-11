import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace RetrievalInformation

variable {ι : Type*}

/-- On the retained support the log ratio of conditioned and dense
attention is the same for every retained key. -/
theorem conditioned_kl (s : Finset ι) (p : ι → ℝ) (m : ℝ)
    (hm : 0 < m)
    (hp : ∀ i ∈ s, 0 < p i)
    (normalized : ∑ i ∈ s, p i / m = 1) :
    (∑ i ∈ s, (p i / m) * (Real.log (p i / m) - Real.log (p i))) =
      -Real.log m := by
  calc
    _ = ∑ i ∈ s, (p i / m) * (-Real.log m) := by
      apply Finset.sum_congr rfl
      intro i hi
      rw [Real.log_div (hp i hi).ne' hm.ne']
      ring
    _ = _ := by rw [← Finset.sum_mul, normalized, one_mul]

noncomputable def crossEntropy (s : Finset ι) (truth forecast : ι → ℝ) : ℝ :=
  ∑ i ∈ s, truth i * (-Real.log (forecast i))

noncomputable def divergence (s : Finset ι) (truth forecast : ι → ℝ) : ℝ :=
  ∑ i ∈ s, truth i * (Real.log (truth i) - Real.log (forecast i))

/-- An expected log-loss comparison is the difference between the
two forecasts' divergences to the same outcome law. -/
theorem log_loss_difference (s : Finset ι) (truth baseline edited : ι → ℝ) :
    crossEntropy s truth baseline - crossEntropy s truth edited =
      divergence s truth baseline - divergence s truth edited := by
  unfold crossEntropy divergence
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- The softmax Fisher quadratic form is the variance of the
logit perturbation under the corresponding categorical weights. -/
theorem fisher_variance (s : Finset ι) (p u : ι → ℝ)
    (normalized : ∑ i ∈ s, p i = 1) :
    (∑ i ∈ s, p i * u i ^ 2) - (∑ i ∈ s, p i * u i) ^ 2 =
      ∑ i ∈ s, p i * (u i - ∑ j ∈ s, p j * u j) ^ 2 := by
  let μ := ∑ i ∈ s, p i * u i
  change (∑ i ∈ s, p i * u i ^ 2) - μ ^ 2 =
    ∑ i ∈ s, p i * (u i - μ) ^ 2
  have expand :
      (∑ i ∈ s, p i * (u i - μ) ^ 2) =
        ∑ i ∈ s, (p i * u i ^ 2 - (p i * u i) * (2 * μ) + p i * μ ^ 2) := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [expand, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
    ← Finset.sum_mul, normalized, one_mul]
  change (∑ i ∈ s, p i * u i ^ 2) - μ ^ 2 =
    (∑ i ∈ s, p i * u i ^ 2) - μ * (2 * μ) + μ ^ 2
  ring

theorem fisher_nonneg (s : Finset ι) (p u : ι → ℝ)
    (normalized : ∑ i ∈ s, p i = 1) (hp : ∀ i ∈ s, 0 ≤ p i) :
    0 ≤ (∑ i ∈ s, p i * u i ^ 2) - (∑ i ∈ s, p i * u i) ^ 2 := by
  rw [fisher_variance s p u normalized]
  exact Finset.sum_nonneg fun i hi => mul_nonneg (hp i hi) (sq_nonneg _)

end RetrievalInformation

#print axioms RetrievalInformation.conditioned_kl
#print axioms RetrievalInformation.log_loss_difference
#print axioms RetrievalInformation.fisher_variance
#print axioms RetrievalInformation.fisher_nonneg
