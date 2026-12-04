import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
## Matching two norms on an allowed line

A unit direction specifies the allowed line. Matching the displacement
norm leaves only the two signed possibilities on that line. The best
result-norm match is controlled by the magnitudes of their inner products
with the base. A constraint that discards one sign cannot improve the
minimum. All statements concern exact real arithmetic.
-/

namespace KAM.MatchedWriteLine

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def resultMismatch (b d w : E) : ℝ :=
  |‖b + w‖ ^ 2 - ‖b + d‖ ^ 2|

private theorem min_abs_sub_neg (x y : ℝ) :
    min |x - y| |(-x) - y| = abs (|x| - |y|) := by
  apply le_antisymm
  · rcases le_total 0 x with hx | hx <;> rcases le_total 0 y with hy | hy
    · rw [abs_of_nonneg hx, abs_of_nonneg hy]
      exact min_le_left _ _
    · rw [abs_of_nonneg hx, abs_of_nonpos hy]
      calc
        min |x - y| |(-x) - y| ≤ |(-x) - y| := min_le_right _ _
        _ = |x - (-y)| := by rw [show (-x) - y = -(x - (-y)) by ring, abs_neg]
    · rw [abs_of_nonpos hx, abs_of_nonneg hy]
      exact min_le_right _ _
    · rw [abs_of_nonpos hx, abs_of_nonpos hy, show (-x) - (-y) = -(x - y) by ring, abs_neg]
      exact min_le_left _ _
  · refine le_min (abs_abs_sub_abs_le_abs_sub x y) ?_
    simpa only [abs_neg] using abs_abs_sub_abs_le_abs_sub (-x) y

/-- A displacement-norm match on the unit line has exactly one of the
two signed coefficients. They coincide at zero displacement. -/
theorem norm_matched_line_iff (u d : E) (unit : ‖u‖ = 1) (t : ℝ) :
    ‖t • u‖ = ‖d‖ ↔ t = ‖d‖ ∨ t = -‖d‖ := by
  rw [norm_smul, Real.norm_eq_abs, unit, mul_one]
  constructor
  · intro h
    rcases le_total 0 t with pos | neg
    · exact Or.inl (by simpa only [abs_of_nonneg pos] using h)
    · rw [abs_of_nonpos neg] at h
      exact Or.inr (by linarith)
  · rintro (rfl | rfl) <;> simp

/-- For a displacement-norm match the only squared result-norm discrepancy
is the difference in the cross term with the base. -/
theorem signed_result_mismatch (b u d : E) (unit : ‖u‖ = 1) (t : ℝ) (dose : |t| = ‖d‖) :
    resultMismatch b d (t • u) = 2 * |t * ⟪b, u⟫ - ⟪b, d⟫| := by
  unfold resultMismatch
  rw [norm_add_sq_real, norm_add_sq_real, norm_smul, Real.norm_eq_abs, unit, mul_one, dose,
    real_inner_smul_right]
  have difference :
      ‖b‖ ^ 2 + 2 * (t * ⟪b, u⟫) + ‖d‖ ^ 2 - (‖b‖ ^ 2 + 2 * ⟪b, d⟫ + ‖d‖ ^ 2) =
        2 * (t * ⟪b, u⟫ - ⟪b, d⟫) := by ring
  rw [difference, abs_mul]
  norm_num

/-- The minimum across the two admissible signs is sharp, including when
the displacement norm is zero. -/
theorem minimum_result_mismatch (b u d : E) (unit : ‖u‖ = 1) :
    min (resultMismatch b d (‖d‖ • u)) (resultMismatch b d ((-‖d‖) • u)) =
      2 * abs (‖d‖ * |⟪b, u⟫| - |⟪b, d⟫|) := by
  rw [signed_result_mismatch b u d unit ‖d‖ (abs_norm d),
    signed_result_mismatch b u d unit (-‖d‖) (by simp)]
  let x := ‖d‖ * ⟪b, u⟫
  let y := ⟪b, d⟫
  have negative : (-‖d‖) * ⟪b, u⟫ = -x := neg_mul _ _
  have magnitude : |x| = ‖d‖ * |⟪b, u⟫| := by
    dsimp only [x]
    rw [abs_mul, abs_norm]
  rw [negative, ← magnitude]
  change min (2 * |x - y|) (2 * |(-x) - y|) = 2 * abs (|x| - |y|)
  have scaled : min (2 * |x - y|) (2 * |(-x) - y|) = 2 * min |x - y| |(-x) - y| := by
    rcases le_total |x - y| |(-x) - y| with h | h
    · rw [min_eq_left (mul_le_mul_of_nonneg_left h (by norm_num)), min_eq_left h]
    · rw [min_eq_right (mul_le_mul_of_nonneg_left h (by norm_num)), min_eq_right h]
  rw [scaled, min_abs_sub_neg]

omit [InnerProductSpace ℝ E] in
private theorem mismatch_zero_iff (b d w : E) :
    resultMismatch b d w = 0 ↔ ‖b + w‖ = ‖b + d‖ := by
  unfold resultMismatch
  rw [abs_eq_zero, sub_eq_zero]
  constructor
  · intro h
    simpa only [Real.sqrt_sq (norm_nonneg _)] using congrArg Real.sqrt h
  · intro h
    rw [h]

/-- An exact two-norm match exists precisely when the two absolute base
projections agree at the required displacement norm. -/
theorem exact_match_iff (b u d : E) (unit : ‖u‖ = 1) :
    (∃ t : ℝ, ‖t • u‖ = ‖d‖ ∧ ‖b + t • u‖ = ‖b + d‖) ↔
      ‖d‖ * |⟪b, u⟫| = |⟪b, d⟫| := by
  have signs :
      (∃ t : ℝ, ‖t • u‖ = ‖d‖ ∧ ‖b + t • u‖ = ‖b + d‖) ↔
        resultMismatch b d (‖d‖ • u) = 0 ∨ resultMismatch b d ((-‖d‖) • u) = 0 := by
    constructor
    · rintro ⟨t, ht, result⟩
      rcases (norm_matched_line_iff u d unit t).mp ht with rfl | rfl
      · exact Or.inl ((mismatch_zero_iff b d _).mpr result)
      · exact Or.inr ((mismatch_zero_iff b d _).mpr result)
    · rintro (pos | neg)
      · exact ⟨‖d‖, (norm_matched_line_iff u d unit _).mpr (Or.inl rfl),
          (mismatch_zero_iff b d _).mp pos⟩
      · exact ⟨-‖d‖, (norm_matched_line_iff u d unit _).mpr (Or.inr rfl),
          (mismatch_zero_iff b d _).mp neg⟩
  have nonnegative_min (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c) :
      a = 0 ∨ c = 0 ↔ min a c = 0 := by
    constructor
    · rintro (rfl | rfl)
      · exact min_eq_left hc
      · exact min_eq_right ha
    · intro hz
      rcases min_eq_iff.mp hz with left | right
      · exact Or.inl left.1
      · exact Or.inr right.1
  have hplus : 0 ≤ resultMismatch b d (‖d‖ • u) := abs_nonneg _
  have hminus : 0 ≤ resultMismatch b d ((-‖d‖) • u) := abs_nonneg _
  rw [signs, nonnegative_min _ _ hplus hminus, minimum_result_mismatch b u d unit,
    mul_eq_zero, abs_eq_zero, sub_eq_zero]
  norm_num

/-- Any additional condition that keeps just one admissible sign retains
this lower bound. -/
theorem line_mismatch_lower_bound (b u d : E) (unit : ‖u‖ = 1) (t : ℝ)
    (matched : ‖t • u‖ = ‖d‖) :
    2 * abs (‖d‖ * |⟪b, u⟫| - |⟪b, d⟫|) ≤ resultMismatch b d (t • u) := by
  rw [← minimum_result_mismatch b u d unit]
  rcases (norm_matched_line_iff u d unit t).mp matched with rfl | rfl
  · exact min_le_left _ _
  · exact min_le_right _ _

/-- Matching the result norm within relative tolerance imposes a necessary
bound on the sharp squared mismatch, with the displacement matched exactly. -/
theorem relative_result_tolerance_requires_bound (b u d : E) (unit : ‖u‖ = 1) (t eps : ℝ)
    (matched : ‖t • u‖ = ‖d‖) (epsNonnegative : 0 ≤ eps)
    (relative : |‖b + t • u‖ - ‖b + d‖| ≤ eps * ‖b + d‖) :
    2 * abs (‖d‖ * |⟪b, u⟫| - |⟪b, d⟫|) ≤ eps * (2 + eps) * ‖b + d‖ ^ 2 := by
  let actual := ‖b + t • u‖
  let wanted := ‖b + d‖
  have actualNonnegative : 0 ≤ actual := norm_nonneg _
  have wantedNonnegative : 0 ≤ wanted := norm_nonneg _
  have sumBound : actual + wanted ≤ (2 + eps) * wanted := by
    have q := (le_abs_self (actual - wanted)).trans relative
    linarith
  have productBound := mul_le_mul relative sumBound (add_nonneg actualNonnegative wantedNonnegative)
    (mul_nonneg epsNonnegative wantedNonnegative)
  have upper : resultMismatch b d (t • u) ≤ eps * (2 + eps) * wanted ^ 2 := by
    change |actual ^ 2 - wanted ^ 2| ≤ eps * (2 + eps) * wanted ^ 2
    rw [show actual ^ 2 - wanted ^ 2 = (actual - wanted) * (actual + wanted) by ring,
      abs_mul, abs_of_nonneg (add_nonneg actualNonnegative wantedNonnegative)]
    calc
      _ ≤ (eps * wanted) * ((2 + eps) * wanted) := productBound
      _ = _ := by ring
  exact (line_mismatch_lower_bound b u d unit t matched).trans upper

/-- With zero true displacement, the two signs yield the same zero write. -/
theorem zero_displacement_unique (u : E) (unit : ‖u‖ = 1) (t : ℝ)
    (matched : ‖t • u‖ = ‖(0 : E)‖) :
    t = 0 := by
  simpa using (norm_matched_line_iff u (0 : E) unit t).mp matched

/-- For base and true displacement e₁, either unit write along e₂ misses
the squared result norm by exactly two. -/
theorem perpendicular_axes_mismatch :
    let b : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 0 1
    let u : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 1 1
    resultMismatch b b u = 2 ∧ resultMismatch b b (-u) = 2 := by
  let b : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 0 1
  let u : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 1 1
  change resultMismatch b b u = 2 ∧ resultMismatch b b (-u) = 2
  have hb : ‖b‖ = 1 := by simp [b, EuclideanSpace.norm_single]
  have hu : ‖u‖ = 1 := by simp [u, EuclideanSpace.norm_single]
  have orthogonal : ⟪b, u⟫ = 0 := by
    simp [b, u, EuclideanSpace.inner_single_left, EuclideanSpace.single_apply,
      show (0 : Fin 2) ≠ 1 by decide]
  have parallel : ⟪b, b⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hb]; norm_num
  have plus := signed_result_mismatch b u b hu 1 (by simp [hb])
  have minus := signed_result_mismatch b u b hu (-1) (by simp [hb])
  constructor
  · simpa [orthogonal, parallel] using plus
  · simpa [orthogonal, parallel] using minus

#print axioms norm_matched_line_iff
#print axioms signed_result_mismatch
#print axioms minimum_result_mismatch
#print axioms exact_match_iff
#print axioms line_mismatch_lower_bound
#print axioms relative_result_tolerance_requires_bound
#print axioms zero_displacement_unique
#print axioms perpendicular_axes_mismatch

end KAM.MatchedWriteLine
