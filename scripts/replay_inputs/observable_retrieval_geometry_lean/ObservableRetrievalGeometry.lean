import ConditionalRouteFisher
import Mathlib.Algebra.Module.Equiv.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.Linarith

/-!
The active key bank specifies covectors on the query feature space. Score
geometry only sees their differential comparisons. Below both the feature
basis and normalized probabilities are handled explicitly.
-/

namespace KAM.ObservableRetrievalGeometry
open scoped BigOperators

variable {I : Type*} [Fintype I]
variable {E U : Type*} [AddCommMonoid E] [Module ℝ E] [AddCommMonoid U] [Module ℝ U]

noncomputable def mean (p a : I → ℝ) : ℝ := ∑ i, p i * a i

noncomputable def lossAt (p a : I → ℝ) (c : ℝ) : ℝ :=
  ∑ i, p i * (a i - c)^2

noncomputable def variance (p a : I → ℝ) : ℝ := lossAt p a (mean p a)

noncomputable def transportedKey (T : E ≃ₗ[ℝ] E) (k : E →ₗ[ℝ] ℝ) : E →ₗ[ℝ] ℝ :=
  k.comp T.symm.toLinearMap

def comparisons (key : I → E →ₗ[ℝ] ℝ) (J : U →ₗ[ℝ] E) (v : U) : I → ℝ :=
  fun i => key i (J v)

noncomputable def observable (p : I → ℝ) (key : I → E →ₗ[ℝ] ℝ)
    (J : U →ₗ[ℝ] E) (v : U) : ℝ :=
  variance p (comparisons key J v)

theorem gauge_pairing (T : E ≃ₗ[ℝ] E) (k : E →ₗ[ℝ] ℝ) (q : E) :
    transportedKey T k (T q) = k q := by
  simp [transportedKey]

omit [Fintype I] in
theorem gauge_comparisons (T : E ≃ₗ[ℝ] E) (key : I → E →ₗ[ℝ] ℝ)
    (J : U →ₗ[ℝ] E) (v : U) :
    comparisons (fun i => transportedKey T (key i)) (T.toLinearMap.comp J) v =
      comparisons key J v := by
  funext i
  exact gauge_pairing T (key i) (J v)

theorem observable_gauge (p : I → ℝ) (T : E ≃ₗ[ℝ] E) (key : I → E →ₗ[ℝ] ℝ)
    (J : U →ₗ[ℝ] E) (v : U) :
    observable p (fun i => transportedKey T (key i)) (T.toLinearMap.comp J) v =
      observable p key J v := by
  unfold observable
  rw [gauge_comparisons]

theorem mean_common_shift (p a : I → ℝ) (c : ℝ) (normalized : ∑ i, p i = 1) :
    mean p (fun i => a i + c) = mean p a + c := by
  simp [mean, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, normalized]

theorem variance_common_shift (p a : I → ℝ) (c : ℝ)
    (normalized : ∑ i, p i = 1) :
    variance p (fun i => a i + c) = variance p a := by
  unfold variance lossAt
  rw [mean_common_shift p a c normalized]
  apply Finset.sum_congr rfl
  intro i _
  congr 2
  ring

theorem observable_key_translation (p : I → ℝ) (key : I → E →ₗ[ℝ] ℝ)
    (common : E →ₗ[ℝ] ℝ) (J : U →ₗ[ℝ] E) (v : U)
    (normalized : ∑ i, p i = 1) :
    observable p (fun i => key i + common) J v = observable p key J v := by
  exact variance_common_shift p (comparisons key J v) (common (J v)) normalized

theorem observable_zero_iff (p : I → ℝ) (key : I → E →ₗ[ℝ] ℝ)
    (J : U →ₗ[ℝ] E) (v : U) (normalized : ∑ i, p i = 1)
    (positive : ∀ i, 0 < p i) :
    observable p key J v = 0 ↔ ∀ i j, (key i - key j) (J v) = 0 := by
  change ConditionalRouteFisher.centeredQuadratic p (comparisons key J v) = 0 ↔ _
  rw [ConditionalRouteFisher.null_iff_common_selected_change _ _ normalized positive]
  simp only [comparisons, LinearMap.sub_apply, sub_eq_zero]

theorem observable_zero_iff_reference (p : I → ℝ) (key : I → E →ₗ[ℝ] ℝ)
    (J : U →ₗ[ℝ] E) (v : U) (ref : I) (normalized : ∑ i, p i = 1)
    (positive : ∀ i, 0 < p i) :
    observable p key J v = 0 ↔ ∀ i, (key i - key ref) (J v) = 0 := by
  rw [observable_zero_iff _ _ _ _ normalized positive]
  simp only [LinearMap.sub_apply, sub_eq_zero]
  constructor
  · intro h i
    exact h i ref
  · intro h i j
    exact (h i).trans (h j).symm

theorem observable_separating_bank (p : I → ℝ) (key : I → E →ₗ[ℝ] ℝ)
    (J : U →ₗ[ℝ] E) (v : U) (normalized : ∑ i, p i = 1)
    (positive : ∀ i, 0 < p i)
    (separates : ∀ x : E, (∀ i j, (key i - key j) x = 0) → x = 0) :
    observable p key J v = 0 ↔ J v = 0 := by
  rw [observable_zero_iff _ _ _ _ normalized positive]
  exact ⟨separates (J v), fun h i j => by rw [h, map_zero]⟩

theorem weighted_center_identity (p a : I → ℝ) (c : ℝ)
    (normalized : ∑ i, p i = 1) :
    lossAt p a c = variance p a + (mean p a - c)^2 := by
  let m := mean p a
  have centered : (∑ i, p i * (a i - m)) = 0 := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, normalized, one_mul, m, mean, sub_self]
  calc
    _ = ∑ i, (p i * (a i - m)^2 + (2 * (m - c)) * (p i * (a i - m)) + p i * (m - c)^2) := by
      unfold lossAt
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by
      simp [variance, lossAt, m, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, centered,
        normalized]

theorem variance_minimizes_center (p a : I → ℝ) (c : ℝ) (normalized : ∑ i, p i = 1) :
    variance p a ≤ lossAt p a c := by
  rw [weighted_center_identity _ _ _ normalized]
  linarith [sq_nonneg (mean p a - c)]

theorem variance_domination (p q a : I → ℝ) (C : ℝ)
    (normalized : ∑ i, p i = 1) (domination : ∀ i, p i ≤ C * q i) :
    variance p a ≤ C * variance q a := by
  refine (variance_minimizes_center p a (mean q a) normalized).trans ?_
  unfold variance lossAt
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  have h := mul_le_mul_of_nonneg_right (domination i) (sq_nonneg (a i - mean q a))
  simpa only [mul_assoc] using h

theorem variance_two_sided (p q a : I → ℝ) (L C : ℝ)
    (normP : ∑ i, p i = 1) (normQ : ∑ i, q i = 1) (posL : 0 ≤ L)
    (lower : ∀ i, L * p i ≤ q i) (upper : ∀ i, q i ≤ C * p i) :
    L * variance p a ≤ variance q a ∧ variance q a ≤ C * variance p a := by
  refine ⟨?_, variance_domination q p a C normQ upper⟩
  refine (mul_le_mul_of_nonneg_left (variance_minimizes_center p a (mean q a) normP) posL).trans ?_
  unfold variance lossAt
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  have h := mul_le_mul_of_nonneg_right (lower i) (sq_nonneg (a i - mean q a))
  simpa only [mul_assoc] using h

end KAM.ObservableRetrievalGeometry
