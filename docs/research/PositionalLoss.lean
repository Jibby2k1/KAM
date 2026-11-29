import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
### Loss of a content-independent predictor on singleton positions

The finite set contains positions that occur as singleton targets. A fixed
predictor can put additional mass outside this set. The theorem gives the
resulting minimum empirical loss on this subpopulation.
-/

namespace KAM.PositionalLoss

open scoped BigOperators

noncomputable def crossEntropy {I : Type*} (targets : Finset I) (q p : I → ℝ) : ℝ :=
  -(∑ i ∈ targets, q i * Real.log (p i))

noncomputable def entropy {I : Type*} (targets : Finset I) (q : I → ℝ) : ℝ :=
  crossEntropy targets q q

theorem weighted_log_ratio_bound (q p : ℝ) (hq : 0 < q) (hp : 0 < p) :
    q * (Real.log p - Real.log q) ≤ p - q := by
  rw [← Real.log_div hp.ne' hq.ne']
  calc
    _ ≤ q * (p / q - 1) :=
      mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos hp hq)) hq.le
    _ = p - q := by
      rw [mul_sub, mul_one, mul_comm q (p / q), div_mul_cancel₀ _ hq.ne']

theorem weighted_log_ratio_strict (q p : ℝ) (hq : 0 < q) (hp : 0 < p) (different : p ≠ q) :
    q * (Real.log p - Real.log q) < p - q := by
  rw [← Real.log_div hp.ne' hq.ne']
  have other : p / q ≠ 1 := fun same => different ((div_eq_iff hq.ne').mp same |>.trans (one_mul q))
  calc
    _ < q * (p / q - 1) :=
      mul_lt_mul_of_pos_left (Real.log_lt_sub_one_of_pos (div_pos hp hq) other) hq
    _ = p - q := by
      rw [mul_sub, mul_one, mul_comm q (p / q), div_mul_cancel₀ _ hq.ne']

/-- The bound strengthens when the predictor spends mass outside target support. -/
theorem cross_entropy_lower_with_mass_slack {I : Type*} (targets : Finset I) (q p : I → ℝ)
    (positiveQ : ∀ i ∈ targets, 0 < q i) (positiveP : ∀ i ∈ targets, 0 < p i)
    (normalizedQ : (∑ i ∈ targets, q i) = 1) :
    entropy targets q + (1 - ∑ i ∈ targets, p i) ≤ crossEntropy targets q p := by
  have sum_bound := Finset.sum_le_sum (s := targets)
    (fun i hi => weighted_log_ratio_bound (q i) (p i) (positiveQ i hi) (positiveP i hi))
  simp only [mul_sub, Finset.sum_sub_distrib, normalizedQ] at sum_bound
  unfold entropy crossEntropy
  linarith

theorem cross_entropy_at_least_entropy {I : Type*} (targets : Finset I) (q p : I → ℝ)
    (positiveQ : ∀ i ∈ targets, 0 < q i) (positiveP : ∀ i ∈ targets, 0 < p i)
    (normalizedQ : (∑ i ∈ targets, q i) = 1) (massP : (∑ i ∈ targets, p i) ≤ 1) :
    entropy targets q ≤ crossEntropy targets q p := by
  linarith [cross_entropy_lower_with_mass_slack targets q p positiveQ positiveP normalizedQ]

theorem cross_entropy_eq_entropy_iff {I : Type*} (targets : Finset I) (q p : I → ℝ)
    (positiveQ : ∀ i ∈ targets, 0 < q i) (positiveP : ∀ i ∈ targets, 0 < p i)
    (normalizedQ : (∑ i ∈ targets, q i) = 1) (massP : (∑ i ∈ targets, p i) ≤ 1) :
    crossEntropy targets q p = entropy targets q ↔ ∀ i ∈ targets, p i = q i := by
  constructor
  · intro equal i hi
    by_contra different
    have sum_bound := Finset.sum_lt_sum
      (fun j hj => weighted_log_ratio_bound (q j) (p j) (positiveQ j hj) (positiveP j hj))
      ⟨i, hi, weighted_log_ratio_strict (q i) (p i) (positiveQ i hi) (positiveP i hi) different⟩
    simp only [mul_sub, Finset.sum_sub_distrib, normalizedQ] at sum_bound
    unfold entropy crossEntropy at equal
    linarith
  · intro equal
    unfold entropy crossEntropy
    rw [Finset.sum_congr rfl (fun i hi => congrArg (fun x => q i * Real.log x) (equal i hi))]

theorem entropy_of_uniform_mass {I : Type*} (targets : Finset I) (q : I → ℝ)
    (uniform : ∀ i ∈ targets, q i = 1 / (targets.card : ℝ))
    (normalized : (∑ i ∈ targets, q i) = 1) :
    entropy targets q = Real.log targets.card := by
  have log_uniform : ∀ i ∈ targets, Real.log (q i) = -Real.log targets.card := by
    intro i hi
    rw [uniform i hi, one_div, Real.log_inv]
  unfold entropy crossEntropy
  rw [Finset.sum_congr rfl (fun i hi => congrArg (q i * ·) (log_uniform i hi)),
    ← Finset.sum_mul, normalized, one_mul, neg_neg]

theorem uniform_targets_loss_at_least_log_card {I : Type*} (targets : Finset I) (q p : I → ℝ)
    (nonempty : targets.Nonempty) (uniform : ∀ i ∈ targets, q i = 1 / (targets.card : ℝ))
    (normalized : (∑ i ∈ targets, q i) = 1)
    (positiveP : ∀ i ∈ targets, 0 < p i) (massP : (∑ i ∈ targets, p i) ≤ 1) :
    Real.log targets.card ≤ crossEntropy targets q p := by
  have card_pos : 0 < (targets.card : ℝ) := by
    exact_mod_cast nonempty.card_pos
  have positiveQ : ∀ i ∈ targets, 0 < q i := by
    intro i hi
    rw [uniform i hi]
    exact one_div_pos.mpr card_pos
  rw [← entropy_of_uniform_mass targets q uniform normalized]
  exact cross_entropy_at_least_entropy targets q p positiveQ positiveP normalized massP

end KAM.PositionalLoss
