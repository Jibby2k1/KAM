import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.SuppliedEventVoice

/-- One coordinate of an affine key with an order coordinate and shared voice flags. -/
def affineKey (bias orderWeight wasWeight byWeight order was byFlag : ℝ) : ℝ :=
  bias + orderWeight * order + wasWeight * was + byWeight * byFlag

theorem shared_voice_uses_only_order
    (bias orderWeight wasWeight byWeight order was byFlag : ℝ) :
    affineKey bias orderWeight wasWeight byWeight order was byFlag -
      affineKey bias orderWeight wasWeight byWeight (-order) was byFlag =
      2 * orderWeight * order := by
  unfold affineKey
  ring

/-- For fixed query and candidate mention order, affine key differences cannot
depend on which shared voice flags appeared in each candidate. -/
theorem marked_affine_key_cannot_reverse_with_voice
    (query bias orderWeight wasWeight byWeight order was₀ by₀ was₁ by₁ : ℝ) :
    ¬ (0 < query * (affineKey bias orderWeight wasWeight byWeight order was₀ by₀ -
        affineKey bias orderWeight wasWeight byWeight (-order) was₀ by₀) ∧
      query * (affineKey bias orderWeight wasWeight byWeight order was₁ by₁ -
        affineKey bias orderWeight wasWeight byWeight (-order) was₁ by₁) < 0) := by
  rw [shared_voice_uses_only_order, shared_voice_uses_only_order]
  exact fun ⟨h₀, h₁⟩ => (not_lt_of_ge h₀.le) h₁

/-- A real-valued query coordinate combining a role sign with printed-key equality. -/
def affineQuery (bias roleWeight matchWeight role : ℝ) (isMatch : Bool) : ℝ :=
  bias + roleWeight * role + matchWeight * (if isMatch then 1 else -1)

/-- Unnormalized score for one target difference and a finite set of nonmatching differences. -/
def pooled {n : ℕ} (query : ℝ → Bool → ℝ) (target : ℝ)
    (filler : Fin n → ℝ) (role : ℝ) : ℝ :=
  query role true * target + query role false * ∑ j, filler j

theorem affine_query_role_difference {n : ℕ} (bias roleWeight matchWeight target : ℝ)
    (filler : Fin n → ℝ) :
    pooled (affineQuery bias roleWeight matchWeight) target filler 1 -
      pooled (affineQuery bias roleWeight matchWeight) target filler (-1) =
      2 * roleWeight * (target + ∑ j, filler j) := by
  simp [pooled, affineQuery]
  ring

theorem balanced_reversed_fillers_block_affine_roles {n : ℕ}
    (bias roleWeight matchWeight target : ℝ) (filler : Fin n → ℝ)
    (balanced : target + ∑ j, filler j = 0) :
    ¬ (0 < pooled (affineQuery bias roleWeight matchWeight) target filler 1 ∧
      pooled (affineQuery bias roleWeight matchWeight) target filler (-1) < 0) := by
  have h := affine_query_role_difference bias roleWeight matchWeight target filler
  rw [balanced, mul_zero] at h
  intro ⟨positive, negative⟩
  linarith

/-- Multiply the displayed order by a signed voice indicator. -/
def conditionedKey (voice order : ℝ) : ℝ := voice * order

theorem conditioned_key_is_layout_antisymmetric (voice order : ℝ) :
    conditionedKey voice (-order) = -conditionedKey voice order := by
  simp [conditionedKey]

theorem conditioned_key_recovers_actor_as_first (voice : ℝ)
    (signed : voice = 1 ∨ voice = -1) :
    conditionedKey voice voice = 1 := by
  rcases signed with rfl | rfl <;> norm_num [conditionedKey]

/-- Same binary-grid function as role times (1 + signed key match) / 2. -/
def gatedQuery (role : ℝ) (isMatch : Bool) : ℝ := if isMatch then role else 0

theorem gated_query_product_form (role : ℝ) (isMatch : Bool) :
    gatedQuery role isMatch = role * (1 + (if isMatch then 1 else -1)) / 2 := by
  cases isMatch <;> simp [gatedQuery]; ring

theorem gated_query_removes_any_nonmatching_fillers {n : ℕ} (target role : ℝ)
    (filler : Fin n → ℝ) :
    pooled gatedQuery target filler role = role * target := by
  simp [pooled, gatedQuery]

theorem guarded_normalized_margin {n : ℕ} (target role : ℝ) (filler : Fin n → ℝ) :
    pooled gatedQuery target filler role / (1 + (n : ℝ)) =
    role * target / (1 + (n : ℝ)) := by
  rw [gated_query_removes_any_nonmatching_fillers]

theorem mean_denominator_preserves_guarded_strict_roles {n : ℕ}
    (target : ℝ) (filler : Fin n → ℝ) (positive : 0 < target) :
    0 < pooled gatedQuery target filler 1 / (1 + (n : ℝ)) ∧
      pooled gatedQuery target filler (-1) / (1 + (n : ℝ)) < 0 := by
  have denom : 0 < 1 + (n : ℝ) := by positivity
  rw [guarded_normalized_margin, guarded_normalized_margin]
  exact ⟨div_pos (by simpa using positive) denom,
    div_neg_of_neg_of_pos (by simpa using neg_lt_zero.mpr positive) denom⟩

theorem more_inactive_fillers_strictly_shrink_positive_normalized_margin {m n : ℕ}
    (target : ℝ) (left : Fin m → ℝ) (right : Fin n → ℝ)
    (positive : 0 < target) (more : m < n) :
    pooled gatedQuery target right 1 / (1 + (n : ℝ)) <
      pooled gatedQuery target left 1 / (1 + (m : ℝ)) := by
  simp only [guarded_normalized_margin, one_mul]
  apply div_lt_div_of_pos_left positive (by positivity)
  exact add_lt_add_left (by exact_mod_cast more : (m : ℝ) < (n : ℝ)) 1

/-- Exact cancellation when invalidly duplicated matches give opposite differences. -/
theorem equal_opposing_matches_tie {n : ℕ} (target role : ℝ) (filler : Fin n → ℝ) :
    pooled gatedQuery target filler role + gatedQuery role true * (-target) = 0 := by
  rw [gated_query_removes_any_nonmatching_fillers]
  simp [gatedQuery]

/-- Bound the leakage of a nonzero unmatched query coefficient. -/
theorem positive_margin_with_bounded_unmatched_leakage {n : ℕ}
    (query : ℝ → Bool → ℝ) (target role radius : ℝ) (filler : Fin n → ℝ)
    (bound : |query role false| ≤ radius)
    (gap : radius * |∑ j, filler j| < query role true * target) :
    0 < pooled query target filler role := by
  let noise := ∑ j, filler j
  have h : |query role false * noise| ≤ radius * |noise| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right bound (abs_nonneg _)
  have h₀ := (abs_le.mp h).1
  change 0 < query role true * target + query role false * noise
  linarith


/-- Scalar pooling summed over each projected dimension reproduces the dot-head score. -/
def vectorPooled {d n : ℕ} (query : Fin d → ℝ → Bool → ℝ)
    (target : Fin d → ℝ) (filler : Fin d → Fin n → ℝ) (role : ℝ) : ℝ :=
  ∑ k, pooled (query k) (target k) (filler k) role

theorem balanced_vector_filler_blocks_affine_roles {d n : ℕ}
    (bias roleWeight matchWeight target : Fin d → ℝ) (filler : Fin d → Fin n → ℝ)
    (balanced : ∀ k, target k + ∑ j, filler k j = 0) :
    let query := fun k => affineQuery (bias k) (roleWeight k) (matchWeight k)
    ¬ (0 < vectorPooled query target filler 1 ∧ vectorPooled query target filler (-1) < 0) := by
  dsimp only
  intro ⟨h₀, h₁⟩
  have heq : ∀ k,
      pooled (affineQuery (bias k) (roleWeight k) (matchWeight k)) (target k) (filler k) 1 =
      pooled (affineQuery (bias k) (roleWeight k) (matchWeight k)) (target k) (filler k) (-1) := by
    intro k
    have h := affine_query_role_difference (bias k) (roleWeight k) (matchWeight k) (target k) (filler k)
    rw [balanced k, mul_zero] at h
    exact sub_eq_zero.mp h
  have same :
      vectorPooled (fun k => affineQuery (bias k) (roleWeight k) (matchWeight k)) target filler 1 =
      vectorPooled (fun k => affineQuery (bias k) (roleWeight k) (matchWeight k)) target filler (-1) :=
    Finset.sum_congr rfl (fun k _ => heq k)
  linarith


/-- Two candidate-bearing records can swap which one receives the supplied match. -/
def addressedScore (qMatch qOther first second common : ℝ) : ℝ :=
  qMatch * first + qOther * (second + common)

theorem exact_key_swap_contrast (qMatch qOther first second common : ℝ) :
    addressedScore qMatch qOther first second common -
      addressedScore qMatch qOther second first common =
      (qMatch - qOther) * (first - second) := by
  unfold addressedScore
  ring

theorem opposed_valid_addresses_require_contrast_above_shared_noise
    (qMatch qOther difference common : ℝ) :
    (0 < addressedScore qMatch qOther difference (-difference) common ∧
      addressedScore qMatch qOther (-difference) difference common < 0) ↔
    |qOther * common| < (qMatch - qOther) * difference := by
  have first : addressedScore qMatch qOther difference (-difference) common =
      (qMatch - qOther) * difference + qOther * common := by
    unfold addressedScore
    ring
  have second : addressedScore qMatch qOther (-difference) difference common =
      -(qMatch - qOther) * difference + qOther * common := by
    unfold addressedScore
    ring
  rw [first, second, abs_lt]
  constructor
  · intro ⟨h₀, h₁⟩
    exact ⟨by linarith, by linarith⟩
  · intro ⟨h₀, h₁⟩
    exact ⟨by linarith, by linarith⟩

end KAM.SuppliedEventVoice
