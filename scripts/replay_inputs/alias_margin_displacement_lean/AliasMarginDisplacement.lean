import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
A two-view displacement certificate for one real dot-product head and two fixed candidate slots.
The second view reverses the target slot. Queries and keys are the vectors actually scored.
-/

noncomputable section

namespace KAM.AliasMarginDisplacement

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def slotMargin (q kA kB : E) : ℝ :=
  ⟪q, kA - kB⟫_ℝ

def middle (x y : E) : E :=
  (1 / 2 : ℝ) • (x + y)

def queryFirstBudget (q₀ q₁ d₀ d₁ : E) : ℝ :=
  ‖q₀ - q₁‖ * ‖d₀‖ + ‖q₁‖ * ‖d₀ - d₁‖

def keyFirstBudget (q₀ q₁ d₀ d₁ : E) : ℝ :=
  ‖q₀ - q₁‖ * ‖d₁‖ + ‖q₀‖ * ‖d₀ - d₁‖

def midpointBudget (q₀ q₁ d₀ d₁ : E) : ℝ :=
  ‖q₀ - q₁‖ * ‖middle d₀ d₁‖ + ‖middle q₀ q₁‖ * ‖d₀ - d₁‖

def reversalBudget (q₀ q₁ d₀ d₁ : E) : ℝ :=
  min (min (queryFirstBudget q₀ q₁ d₀ d₁) (keyFirstBudget q₀ q₁ d₀ d₁))
    (midpointBudget q₀ q₁ d₀ d₁)

theorem slot_margin_eq_score_difference (q kA kB : E) :
    slotMargin q kA kB = ⟪q, kA⟫_ℝ - ⟪q, kB⟫_ℝ := by
  simp only [slotMargin, inner_sub_right]

/-- Each signed term is the mean of the two swap-order contributions for that side. -/
theorem midpoint_margin_drop (q₀ q₁ d₀ d₁ : E) :
    ⟪q₀, d₀⟫_ℝ - ⟪q₁, d₁⟫_ℝ =
      ⟪q₀ - q₁, middle d₀ d₁⟫_ℝ + ⟪middle q₀ q₁, d₀ - d₁⟫_ℝ := by
  simp only [middle, inner_sub_left, inner_sub_right, inner_add_left, inner_add_right,
    real_inner_smul_left, real_inner_smul_right]
  ring

private theorem norm_middle_le (x y : E) :
    ‖middle x y‖ ≤ (1 / 2 : ℝ) * (‖x‖ + ‖y‖) := by
  rw [middle, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by norm_num)]
  exact mul_le_mul_of_nonneg_left (norm_add_le _ _) (by norm_num)

/-- The midpoint budget is at most the average of the two endpoint budgets. -/
theorem midpoint_budget_le_mean_endpoint_budgets (q₀ q₁ d₀ d₁ : E) :
    midpointBudget q₀ q₁ d₀ d₁ ≤
      (queryFirstBudget q₀ q₁ d₀ d₁ + keyFirstBudget q₀ q₁ d₀ d₁) / 2 := by
  calc
    _ ≤ ‖q₀ - q₁‖ * ((1 / 2 : ℝ) * (‖d₀‖ + ‖d₁‖)) +
        ((1 / 2 : ℝ) * (‖q₀‖ + ‖q₁‖)) * ‖d₀ - d₁‖ :=
      add_le_add (mul_le_mul_of_nonneg_left (norm_middle_le d₀ d₁) (norm_nonneg _))
        (mul_le_mul_of_nonneg_right (norm_middle_le q₀ q₁) (norm_nonneg _))
    _ = _ := by
      rw [queryFirstBudget, keyFirstBudget]
      ring

private theorem margin_drop_le_budget (q₀ q₁ d₀ d₁ : E) :
    ⟪q₀, d₀⟫_ℝ - ⟪q₁, d₁⟫_ℝ ≤ reversalBudget q₀ q₁ d₀ d₁ := by
  have queryFirst :
      ⟪q₀, d₀⟫_ℝ - ⟪q₁, d₁⟫_ℝ = ⟪q₀ - q₁, d₀⟫_ℝ + ⟪q₁, d₀ - d₁⟫_ℝ := by
    simp only [inner_sub_left, inner_sub_right]
    ring
  have keyFirst :
      ⟪q₀, d₀⟫_ℝ - ⟪q₁, d₁⟫_ℝ = ⟪q₀ - q₁, d₁⟫_ℝ + ⟪q₀, d₀ - d₁⟫_ℝ := by
    simp only [inner_sub_left, inner_sub_right]
    ring
  apply le_min
  · apply le_min
    · rw [queryFirst]
      exact add_le_add (real_inner_le_norm _ _) (real_inner_le_norm _ _)
    · rw [keyFirst]
      exact add_le_add (real_inner_le_norm _ _) (real_inner_le_norm _ _)
  · rw [midpoint_margin_drop]
    exact add_le_add (real_inner_le_norm _ _) (real_inner_le_norm _ _)

/-- The view-specific positive scales convert observed margins into raw dot requirements. -/
theorem scaled_alias_reversal_requires_displacement
    (q₀ q₁ kA₀ kB₀ kA₁ kB₁ : E) {s₀ s₁ δ₀ δ₁ : ℝ}
    (scale₀ : 0 < s₀) (scale₁ : 0 < s₁)
    (first : δ₀ ≤ s₀ * slotMargin q₀ kA₀ kB₀)
    (second : δ₁ ≤ -(s₁ * slotMargin q₁ kA₁ kB₁)) :
    δ₀ / s₀ + δ₁ / s₁ ≤ reversalBudget q₀ q₁ (kA₀ - kB₀) (kA₁ - kB₁) := by
  have left : δ₀ / s₀ ≤ slotMargin q₀ kA₀ kB₀ :=
    (div_le_iff₀ scale₀).2 (by simpa only [mul_comm] using first)
  have right : δ₁ / s₁ ≤ -(slotMargin q₁ kA₁ kB₁) :=
    (div_le_iff₀ scale₁).2 (by simpa only [mul_neg, mul_comm] using second)
  calc
    _ ≤ slotMargin q₀ kA₀ kB₀ - slotMargin q₁ kA₁ kB₁ := by linarith
    _ ≤ _ := margin_drop_le_budget _ _ _ _

/-- A fixed attention scale multiplies the whole necessary displacement budget. -/
theorem common_scale_alias_reversal_requires_displacement
    (q₀ q₁ kA₀ kB₀ kA₁ kB₁ : E) {s δ₀ δ₁ : ℝ}
    (scale : 0 < s)
    (first : δ₀ ≤ s * slotMargin q₀ kA₀ kB₀)
    (second : δ₁ ≤ -(s * slotMargin q₁ kA₁ kB₁)) :
    δ₀ + δ₁ ≤ s * reversalBudget q₀ q₁ (kA₀ - kB₀) (kA₁ - kB₁) := by
  have bound := scaled_alias_reversal_requires_displacement q₀ q₁ kA₀ kB₀ kA₁ kB₁
    scale scale first second
  rw [← add_div] at bound
  simpa only [mul_comm] using (div_le_iff₀ scale).1 bound

/-- A common shift of both keys leaves the full displacement requirement on the query. -/
theorem alias_reversal_query_only_under_common_key_shift
    (q₀ q₁ kA kB shift : E) {δ₀ δ₁ : ℝ}
    (first : δ₀ ≤ slotMargin q₀ kA kB)
    (second : δ₁ ≤ -(slotMargin q₁ (kA + shift) (kB + shift))) :
    δ₀ + δ₁ ≤ ‖q₀ - q₁‖ * ‖kA - kB‖ := by
  have cancel : (kA + shift) - (kB + shift) = kA - kB := by abel
  have drop : δ₀ + δ₁ ≤ ⟪q₀ - q₁, kA - kB⟫_ℝ := by
    simp only [slotMargin, cancel] at first second
    rw [inner_sub_left]
    linarith
  exact drop.trans (real_inner_le_norm _ _)

/-- With the query fixed, only differential candidate-key motion can provide the reversal. -/
theorem alias_reversal_key_only
    (q kA₀ kB₀ kA₁ kB₁ : E) {δ₀ δ₁ : ℝ}
    (first : δ₀ ≤ slotMargin q kA₀ kB₀)
    (second : δ₁ ≤ -(slotMargin q kA₁ kB₁)) :
    δ₀ + δ₁ ≤ ‖q‖ * ‖(kA₀ - kB₀) - (kA₁ - kB₁)‖ := by
  have drop : δ₀ + δ₁ ≤ ⟪q, (kA₀ - kB₀) - (kA₁ - kB₁)⟫_ℝ := by
    simp only [slotMargin] at first second
    rw [inner_sub_right]
    linarith
  exact drop.trans (real_inner_le_norm _ _)

/-- An upper bound on the signed query contribution leaves a necessary signed key contribution. -/
theorem midpoint_key_contribution_supplies_remaining_margin
    (q₀ q₁ d₀ d₁ : E) {δ₀ δ₁ queryCredit : ℝ}
    (first : δ₀ ≤ ⟪q₀, d₀⟫_ℝ) (second : δ₁ ≤ -⟪q₁, d₁⟫_ℝ)
    (credit : ⟪q₀ - q₁, middle d₀ d₁⟫_ℝ ≤ queryCredit) :
    δ₀ + δ₁ - queryCredit ≤ ⟪middle q₀ q₁, d₀ - d₁⟫_ℝ := by
  linarith [midpoint_margin_drop q₀ q₁ d₀ d₁]

/-- The query-only and key-only inequalities are attained at strictly positive margins. -/
theorem one_sided_reversal_bounds_are_sharp_on_real_line :
    slotMargin (1 : ℝ) 1 0 = 1 ∧ slotMargin (-2 : ℝ) 1 0 = -2 ∧
    ‖(1 : ℝ) - (-2)‖ * ‖(1 : ℝ) - 0‖ = 3 ∧
    slotMargin (1 : ℝ) (-2) 0 = -2 ∧
    ‖(1 : ℝ)‖ * ‖((1 : ℝ) - 0) - ((-2 : ℝ) - 0)‖ = 3 := by
  norm_num [slotMargin, RCLike.inner_apply, Real.norm_eq_abs]

/-- In two dimensions the midpoint bound is attained and strictly improves both endpoint bounds. -/
theorem midpoint_improves_both_endpoints_sharply_in_plane :
    ∃ q₀ q₁ d₀ d₁ : EuclideanSpace ℝ (Fin 2),
      ⟪q₀, d₀⟫_ℝ = 2 ∧ ⟪q₁, d₁⟫_ℝ = -2 ∧
      midpointBudget q₀ q₁ d₀ d₁ = 4 ∧ reversalBudget q₀ q₁ d₀ d₁ = 4 ∧
      4 < queryFirstBudget q₀ q₁ d₀ d₁ ∧ 4 < keyFirstBudget q₀ q₁ d₀ d₁ := by
  let e : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 0 1
  let f : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 1 1
  let u := e + f
  let v := f - e
  let w := e - f
  have he : ‖e‖ = 1 := by simp [e, EuclideanSpace.norm_single]
  have hf : ‖f‖ = 1 := by simp [f, EuclideanSpace.norm_single]
  have orth : ⟪e, f⟫_ℝ = 0 := by
    simp [e, f, EuclideanSpace.inner_single_left, EuclideanSpace.single_apply]
  have orth' : ⟪f, e⟫_ℝ = 0 := by rw [real_inner_comm, orth]
  have uSquared : ‖u‖ ^ 2 = 2 := by
    change ‖e + f‖ ^ 2 = 2
    rw [pow_two, norm_add_sq_eq_norm_sq_add_norm_sq_real orth, he, hf]
    norm_num
  have vSquared : ‖v‖ ^ 2 = 2 := by
    change ‖f - e‖ ^ 2 = 2
    rw [pow_two, (norm_sub_sq_eq_norm_sq_add_norm_sq_iff_real_inner_eq_zero f e).2 orth', he, hf]
    norm_num
  have wSquared : ‖w‖ ^ 2 = 2 := by
    change ‖e - f‖ ^ 2 = 2
    rw [pow_two, (norm_sub_sq_eq_norm_sq_add_norm_sq_iff_real_inner_eq_zero e f).2 orth, he, hf]
    norm_num
  have normAboveOne {x : EuclideanSpace ℝ (Fin 2)} (square : ‖x‖ ^ 2 = 2) : 1 < ‖x‖ := by
    by_contra! small
    nlinarith only [square, small, mul_nonneg (sub_nonneg.mpr small) (norm_nonneg x)]
  have neg : w = -v := by dsimp [w, v]; abel
  have posMargin : ⟪u, u⟫_ℝ = 2 := by rw [real_inner_self_eq_norm_sq, uSquared]
  have negMargin : ⟪v, w⟫_ℝ = -2 := by
    rw [neg, inner_neg_right, real_inner_self_eq_norm_sq, vSquared]
  have diffQuery : u - v = (2 : ℝ) • e := by
    dsimp [u, v]
    rw [two_smul]
    abel
  have diffKeys : u - w = (2 : ℝ) • f := by
    dsimp [u, w]
    rw [two_smul]
    abel
  have qMid : middle u v = f := by
    have sum : u + v = (2 : ℝ) • f := by
      dsimp [u, v]
      rw [two_smul]
      abel
    rw [middle, sum, smul_smul]
    norm_num
  have kMid : middle u w = e := by
    have sum : u + w = (2 : ℝ) • e := by
      dsimp [u, w]
      rw [two_smul]
      abel
    rw [middle, sum, smul_smul]
    norm_num
  have normQ : ‖u - v‖ = 2 := by
    rw [diffQuery, norm_smul, he]
    norm_num [Real.norm_eq_abs]
  have normK : ‖u - w‖ = 2 := by
    rw [diffKeys, norm_smul, hf]
    norm_num [Real.norm_eq_abs]
  have midpoint : midpointBudget u v u w = 4 := by
    norm_num [midpointBudget, qMid, kMid, he, hf, normQ, normK]
  have queryPath : 4 < queryFirstBudget u v u w := by
    rw [queryFirstBudget, normQ, normK]
    linarith [normAboveOne uSquared, normAboveOne vSquared]
  have keyPath : 4 < keyFirstBudget u v u w := by
    rw [keyFirstBudget, normQ, normK]
    linarith [normAboveOne uSquared, normAboveOne wSquared]
  have combined : reversalBudget u v u w = 4 := by
    rw [reversalBudget, midpoint, min_eq_right (le_min queryPath.le keyPath.le)]
  exact ⟨u, v, u, w, posMargin, negMargin, midpoint, combined, queryPath, keyPath⟩

end KAM.AliasMarginDisplacement
