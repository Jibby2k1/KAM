import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Algebra.Order.BigOperators.Group.Finset

open scoped BigOperators

namespace FinitePredictiveBudget

noncomputable def normalizer (z : ℝ) : ℝ := Real.log (1 + Real.exp z)
noncomputable def probability (z : ℝ) : ℝ := Real.exp z / (1 + Real.exp z)
noncomputable def logLoss (z y : ℝ) : ℝ := normalizer z - y * z

theorem log_probability (z : ℝ) :
    Real.log (probability z) = z - normalizer z := by
  have h : 0 < 1 + Real.exp z := by linarith [Real.exp_pos z]
  unfold probability normalizer
  rw [Real.log_div (Real.exp_pos z).ne' h.ne', Real.log_exp]

theorem sub_probability (z : ℝ) :
    1 - probability z = 1 / (1 + Real.exp z) := by
  have h : 0 < 1 + Real.exp z := by linarith [Real.exp_pos z]
  unfold probability
  rw [sub_div' h.ne']
  ring_nf

theorem log_complement (z : ℝ) :
    Real.log (1 - probability z) = -normalizer z := by
  have h : 0 < 1 + Real.exp z := by linarith [Real.exp_pos z]
  rw [sub_probability, Real.log_div one_ne_zero h.ne', Real.log_one, zero_sub]
  rfl

theorem probability_pos (z : ℝ) : 0 < probability z := by
  unfold probability
  positivity

theorem complement_pos (z : ℝ) : 0 < 1 - probability z := by
  rw [sub_probability]
  positivity

noncomputable def binaryKL (z w : ℝ) : ℝ :=
  probability z * (Real.log (probability z) - Real.log (probability w)) +
    (1 - probability z) * (Real.log (1 - probability z) - Real.log (1 - probability w))

/-- The exact old-to-new KL for one logistic prediction is the
    log-normalizer remainder after its first-order term. -/
theorem binaryKL_eq_remainder (z w : ℝ) :
    binaryKL z w = normalizer w - normalizer z - probability z * (w - z) := by
  simp only [binaryKL, log_probability, log_complement]
  ring

/-- The fitted target contributes only the first-order residual to the exact
    change in logistic log loss. The separate KL term is label independent. -/
theorem loss_change (z w y : ℝ) :
    logLoss w y - logLoss z y = binaryKL z w + (probability z - y) * (w - z) := by
  rw [binaryKL_eq_remainder]
  unfold logLoss
  ring

private theorem weighted_log_lower {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    p - q ≤ p * (Real.log p - Real.log q) := by
  have hlog := Real.log_le_sub_one_of_pos (div_pos hq hp)
  rw [Real.log_div hq.ne' hp.ne'] at hlog
  have hm := mul_le_mul_of_nonneg_left hlog hp.le
  have hratio : p * (q / p - 1) = q - p := by
    field_simp
  rw [hratio] at hm
  linarith

theorem binaryKL_nonnegative (z w : ℝ) : 0 ≤ binaryKL z w := by
  have h1 := weighted_log_lower (probability_pos z) (probability_pos w)
  have h2 := weighted_log_lower (complement_pos z) (complement_pos w)
  unfold binaryKL
  linarith

/-- The KL remainder at a third prediction supplies the gap in the
    supporting-plane inequality for old-to-new KL. -/
theorem binaryKL_tangent (a b c : ℝ) :
    (probability b - probability a) * (c - b) ≤ binaryKL a c - binaryKL a b := by
  have h := binaryKL_nonnegative b c
  rw [binaryKL_eq_remainder] at h
  rw [binaryKL_eq_remainder, binaryKL_eq_remainder]
  linarith

/-- The supporting-plane inequality adds across frozen logit observations. -/
theorem finite_KL_tangent {ι : Type*} (s : Finset ι) (a b c : ι → ℝ) :
    (∑ i ∈ s, (probability (b i) - probability (a i)) * (c i - b i)) ≤
      (∑ i ∈ s, binaryKL (a i) (c i)) - (∑ i ∈ s, binaryKL (a i) (b i)) := by
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_le_sum fun i _ => binaryKL_tangent (a i) (b i) (c i)

/-- A soft-label fit makes the KL tangent oppose the original gradient
    with weight t. If the KL tangent is a global lower bound, the fitted
    point minimizes the original objective inside its exact KL budget. -/
theorem finite_budget_optimal {A : Type*} (kl linear : A → ℝ) (u v : A) (t : ℝ)
    (ht : 0 < t) (ht1 : t ≤ 1)
    (tangent : -t * (linear v - linear u) ≤ kl v - kl u)
    (feasible : kl v ≤ kl u) :
    kl u + linear u ≤ kl v + linear v := by
  by_contra! improve
  have hg : 0 ≤ linear v - linear u := by
    by_contra! neg
    have product := mul_pos ht (neg_pos.mpr neg)
    nlinarith
  have product := mul_nonneg (sub_nonneg.mpr ht1) hg
  nlinarith

/-- A strict KL tangent away from the fitted point makes the optimum unique. -/
theorem finite_budget_unique {A : Type*} (kl linear : A → ℝ) (u v : A) (t : ℝ)
    (ht1 : t ≤ 1)
    (tangent : u ≠ v → -t * (linear v - linear u) < kl v - kl u)
    (feasible : kl v ≤ kl u)
    (tie : kl u + linear u = kl v + linear v) :
    u = v := by
  by_contra different
  have strict := tangent different
  have hg : 0 ≤ linear v - linear u := by linarith
  have product := mul_nonneg (sub_nonneg.mpr ht1) hg
  nlinarith

/-- A soft-label stationarity condition against a feasible competitor
    certifies lower fitted log loss at the chosen finite KL budget.
    The logits may be restricted to any common affine design. -/
theorem finite_logLoss_optimal {ι : Type*} (s : Finset ι) (a b c y : ι → ℝ)
    (t : ℝ) (ht : 0 < t) (ht1 : t ≤ 1)
    (stationary :
      (∑ i ∈ s, (probability (b i) - probability (a i)) * (c i - b i)) =
        -t * (∑ i ∈ s, (probability (a i) - y i) * (c i - b i)))
    (feasible : (∑ i ∈ s, binaryKL (a i) (c i)) ≤ (∑ i ∈ s, binaryKL (a i) (b i))) :
    (∑ i ∈ s, logLoss (b i) (y i)) ≤ (∑ i ∈ s, logLoss (c i) (y i)) := by
  let K : (ι → ℝ) → ℝ := fun w => ∑ i ∈ s, binaryKL (a i) (w i)
  let L : (ι → ℝ) → ℝ := fun w => ∑ i ∈ s, (probability (a i) - y i) * (w i - a i)
  have hL : L c - L b = ∑ i ∈ s, (probability (a i) - y i) * (c i - b i) := by
    dsimp [L]
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hT : -t * (L c - L b) ≤ K c - K b := by
    rw [hL, ← stationary]
    exact finite_KL_tangent s a b c
  have hLoss (w : ι → ℝ) :
      (∑ i ∈ s, logLoss (w i) (y i)) - (∑ i ∈ s, logLoss (a i) (y i)) = K w + L w := by
    dsimp [K, L]
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => loss_change (a i) (w i) (y i)
  have optimal := finite_budget_optimal K L b c t ht ht1 hT feasible
  linarith [hLoss b, hLoss c]

end FinitePredictiveBudget

#print axioms FinitePredictiveBudget.binaryKL_eq_remainder
#print axioms FinitePredictiveBudget.loss_change
#print axioms FinitePredictiveBudget.finite_budget_optimal
#print axioms FinitePredictiveBudget.finite_budget_unique
#print axioms FinitePredictiveBudget.binaryKL_nonnegative
#print axioms FinitePredictiveBudget.finite_KL_tangent
#print axioms FinitePredictiveBudget.finite_logLoss_optimal
