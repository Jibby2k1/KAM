import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
A finite uniform context-by-cue census for a single teacher block.
Only the target mode's sign-square property is needed for orthogonal projection.
-/

noncomputable section

namespace KAM.NormalizedWalshFactorBound

open scoped BigOperators InnerProductSpace

def average {I : Type*} [Fintype I] (g : I → ℝ) : ℝ :=
  (Fintype.card I : ℝ)⁻¹ * ∑ i, g i

private theorem average_add {I : Type*} [Fintype I] (f g : I → ℝ) :
    average (fun i => f i + g i) = average f + average g := by
  simp only [average, Finset.sum_add_distrib, mul_add]

private theorem average_sub {I : Type*} [Fintype I] (f g : I → ℝ) :
    average (fun i => f i - g i) = average f - average g := by
  simp only [average, Finset.sum_sub_distrib, mul_sub]

private theorem average_mul_const {I : Type*} [Fintype I] (c : ℝ) (f : I → ℝ) :
    average (fun i => c * f i) = c * average f := by
  simp only [average, ← Finset.mul_sum]
  ring

private theorem average_le {I : Type*} [Fintype I] {f g : I → ℝ} (h : ∀ i, f i ≤ g i) :
    average f ≤ average g := by
  unfold average
  exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => h i) (by positivity)

private theorem average_nonneg {I : Type*} [Fintype I] {f : I → ℝ} (h : ∀ i, 0 ≤ f i) :
    0 ≤ average f := by
  exact mul_nonneg (by positivity) (Finset.sum_nonneg fun i _ => h i)

private theorem average_const {I : Type*} [Fintype I] [Nonempty I] (x : ℝ) :
    average (fun _ : I => x) = x := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  simp only [average, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [← mul_assoc, inv_mul_cancel₀ hn, one_mul]

variable {Z C E : Type*} [Fintype Z] [Fintype C] [Nonempty C]
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The matching coefficient is kept separately at each context. -/
def coefficient (χ : C → ℝ) (f : Z → C → E) (z : Z) : E :=
  (Fintype.card C : ℝ)⁻¹ • ∑ s, χ s • f z s

def teacher (χ : C → ℝ) (v : Z → E) (z : Z) (s : C) : E :=
  χ s • v z

def amplitudeEnergy (v : Z → E) : ℝ :=
  average fun z => ‖v z‖ ^ 2

def featureEnergy (f : Z → C → E) : ℝ :=
  average fun z => average fun s => ‖f z s‖ ^ 2

def alignment (f t : Z → C → E) : ℝ :=
  average fun z => average fun s => ⟪f z s, t z s⟫_ℝ

def squaredError (f t : Z → C → E) : ℝ :=
  featureEnergy fun z s => f z s - t z s

def matchingEnergy (χ : C → ℝ) (f : Z → C → E) : ℝ :=
  amplitudeEnergy (coefficient χ f)

def residualEnergy (χ : C → ℝ) (f : Z → C → E) : ℝ :=
  squaredError f (teacher χ (coefficient χ f))

/-- The zero-reference normalized score. For a balanced teacher this is the
    squared-error score relative to the constant mean teacher. -/
def finiteR2 (f t : Z → C → E) : ℝ :=
  1 - squaredError f t / featureEnergy t

omit [Nonempty C] in
/-- The full cue alignment depends on the one matching coefficient only. -/
theorem alignment_equals_matching_coefficient (χ : C → ℝ) (f : Z → C → E) (v : Z → E) :
    alignment f (teacher χ v) = average fun z => ⟪coefficient χ f z, v z⟫_ℝ := by
  unfold alignment
  congr 1
  funext z
  simp only [average, teacher, coefficient, real_inner_smul_left, real_inner_smul_right, sum_inner]

omit [Fintype Z] [Nonempty C] in
/-- For a balanced nonconstant sign mode each fixed-context teacher mean is zero. -/
theorem balanced_teacher_has_zero_cue_mean (χ : C → ℝ) (v : Z → E) (z : Z)
    (balanced : (∑ s, χ s) = 0) :
    (Fintype.card C : ℝ)⁻¹ • (∑ s, teacher χ v z s) = 0 := by
  simp only [teacher, ← Finset.sum_smul, balanced, zero_smul, smul_zero]

theorem sign_teacher_energy (χ : C → ℝ) (v : Z → E)
    (sign : ∀ s, χ s ^ 2 = 1) :
    featureEnergy (teacher χ v) = amplitudeEnergy v := by
  unfold featureEnergy amplitudeEnergy
  congr 1
  funext z
  have same (s : C) : ‖teacher χ v z s‖ ^ 2 = ‖v z‖ ^ 2 := by
    rw [teacher, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, sign, one_mul]
  simp only [same, average_const]

omit [Nonempty C] in
private theorem squared_error_expansion (f t : Z → C → E) :
    squaredError f t = featureEnergy f + featureEnergy t - 2 * alignment f t := by
  unfold squaredError featureEnergy alignment
  simp only [norm_sub_sq_real, average_add, average_sub, average_mul_const]
  ring

omit [InnerProductSpace ℝ E] in
private theorem amplitude_nonneg (v : Z → E) : 0 ≤ amplitudeEnergy v :=
  average_nonneg fun _ => sq_nonneg _

omit [Nonempty C] [InnerProductSpace ℝ E] in
private theorem feature_nonneg (f : Z → C → E) : 0 ≤ featureEnergy f :=
  average_nonneg fun _ => average_nonneg fun _ => sq_nonneg _

private theorem average_inner_abs_le (u v : Z → E) :
    |average (fun z => ⟪u z, v z⟫_ℝ)| ≤
      Real.sqrt (amplitudeEnergy u) * Real.sqrt (amplitudeEnergy v) := by
  let w := (Fintype.card Z : ℝ)⁻¹
  have wNonneg : 0 ≤ w := by positivity
  have sums :
      |∑ z, ⟪u z, v z⟫_ℝ| ≤
        Real.sqrt (∑ z, ‖u z‖ ^ 2) * Real.sqrt (∑ z, ‖v z‖ ^ 2) := by
    calc
      _ ≤ ∑ z, |⟪u z, v z⟫_ℝ| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ z, ‖u z‖ * ‖v z‖ := Finset.sum_le_sum (fun z _ => abs_real_inner_le_norm _ _)
      _ ≤ _ := Real.sum_mul_le_sqrt_mul_sqrt _ _ _
  change |w * ∑ z, ⟪u z, v z⟫_ℝ| ≤
    Real.sqrt (w * ∑ z, ‖u z‖ ^ 2) * Real.sqrt (w * ∑ z, ‖v z‖ ^ 2)
  rw [abs_mul, abs_of_nonneg wNonneg, Real.sqrt_mul wNonneg, Real.sqrt_mul wNonneg]
  calc
    _ ≤ w * (Real.sqrt (∑ z, ‖u z‖ ^ 2) * Real.sqrt (∑ z, ‖v z‖ ^ 2)) :=
      mul_le_mul_of_nonneg_left sums wNonneg
    _ = (Real.sqrt w * Real.sqrt w) *
        (Real.sqrt (∑ z, ‖u z‖ ^ 2) * Real.sqrt (∑ z, ‖v z‖ ^ 2)) := by
      rw [Real.mul_self_sqrt wNonneg]
    _ = _ := by ring

omit [Nonempty C] in
/-- Cauchy–Schwarz bounds the signed alignment, including cancellation. -/
theorem alignment_abs_le_matching_energy (χ : C → ℝ) (f : Z → C → E) (v : Z → E) :
    |alignment f (teacher χ v)| ≤ Real.sqrt (matchingEnergy χ f) * Real.sqrt (amplitudeEnergy v) := by
  rw [alignment_equals_matching_coefficient]
  exact average_inner_abs_le _ _

omit [Fintype Z] in
/-- Projecting the sign teacher onto its own mode recovers the amplitude. -/
theorem coefficient_of_sign_teacher (χ : C → ℝ) (v : Z → E) (z : Z)
    (sign : ∀ s, χ s ^ 2 = 1) :
    coefficient χ (teacher χ v) z = v z := by
  have hn : (Fintype.card C : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  simp only [coefficient, teacher, smul_smul, ← pow_two, sign]
  rw [← Finset.sum_smul]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one, smul_smul,
    inv_mul_cancel₀ hn, one_smul]

omit [Fintype Z] in
/-- The residual is orthogonal to the target mode at every context. -/
theorem residual_has_zero_matching_coefficient (χ : C → ℝ) (f : Z → C → E) (z : Z)
    (sign : ∀ s, χ s ^ 2 = 1) :
    coefficient χ (fun z s => f z s - teacher χ (coefficient χ f) z s) z = 0 := by
  have split :
      coefficient χ (fun z s => f z s - teacher χ (coefficient χ f) z s) z =
        coefficient χ f z - coefficient χ (teacher χ (coefficient χ f)) z := by
    simp only [coefficient, smul_sub, Finset.sum_sub_distrib]
  rw [split, coefficient_of_sign_teacher _ _ _ sign, sub_self]

/-- The leftover energy is a nonnegative difference of full and matching energies. -/
theorem residual_equals_full_minus_matching (χ : C → ℝ) (f : Z → C → E)
    (sign : ∀ s, χ s ^ 2 = 1) :
    residualEnergy χ f = featureEnergy f - matchingEnergy χ f := by
  rw [residualEnergy, squared_error_expansion, sign_teacher_energy _ _ sign,
    alignment_equals_matching_coefficient]
  simp only [real_inner_self_eq_norm_sq, matchingEnergy, amplitudeEnergy]
  ring

/-- The score error retains the entire residual and the matching approximation error. -/
theorem exact_block_error_split (χ : C → ℝ) (f : Z → C → E) (v : Z → E)
    (sign : ∀ s, χ s ^ 2 = 1) :
    squaredError f (teacher χ v) =
      residualEnergy χ f + amplitudeEnergy (fun z => coefficient χ f z - v z) := by
  rw [squared_error_expansion, sign_teacher_energy _ _ sign,
    residual_equals_full_minus_matching _ _ sign, alignment_equals_matching_coefficient]
  simp only [matchingEnergy, amplitudeEnergy, norm_sub_sq_real, average_add, average_sub, average_mul_const]
  ring

theorem matching_energy_le_full_feature (χ : C → ℝ) (f : Z → C → E) (sign : ∀ s, χ s ^ 2 = 1) :
    matchingEnergy χ f ≤ featureEnergy f := by
  have h : 0 ≤ residualEnergy χ f := feature_nonneg _
  rw [residual_equals_full_minus_matching _ _ sign] at h
  linarith

/-- The full normalized bound includes the nonmatching energy, even for large matching energy. -/
theorem normalized_error_retains_other_modes (χ : C → ℝ) (f : Z → C → E) (v : Z → E)
    (sign : ∀ s, χ s ^ 2 = 1) (teacherPositive : 0 < amplitudeEnergy v) :
    residualEnergy χ f / amplitudeEnergy v +
        (1 - Real.sqrt (matchingEnergy χ f / amplitudeEnergy v)) ^ 2 ≤
      squaredError f (teacher χ v) / amplitudeEnergy v := by
  let m := matchingEnergy χ f
  let t := amplitudeEnergy v
  have m_nonneg : 0 ≤ m := amplitude_nonneg _
  have t_nonneg : 0 ≤ t := teacherPositive.le
  have signed : alignment f (teacher χ v) ≤ Real.sqrt m * Real.sqrt t :=
    (le_abs_self _).trans (alignment_abs_le_matching_energy χ f v)
  have geo : residualEnergy χ f + (Real.sqrt t - Real.sqrt m) ^ 2 ≤ squaredError f (teacher χ v) := by
    rw [squared_error_expansion, sign_teacher_energy _ _ sign,
      residual_equals_full_minus_matching _ _ sign]
    change featureEnergy f - m + (Real.sqrt t - Real.sqrt m) ^ 2 ≤
      featureEnergy f + t - 2 * alignment f (teacher χ v)
    nlinarith only [signed, Real.sq_sqrt m_nonneg, Real.sq_sqrt t_nonneg]
  have normalized := div_le_div_of_nonneg_right geo t_nonneg
  have denominator : Real.sqrt t ≠ 0 := ne_of_gt (Real.sqrt_pos.2 teacherPositive)
  have rewrite : (Real.sqrt t - Real.sqrt m) ^ 2 / t =
      (1 - Real.sqrt (m / t)) ^ 2 := by
    rw [Real.sqrt_div m_nonneg, ← div_self denominator, ← sub_div, div_pow, Real.sq_sqrt t_nonneg]
  rw [add_div, rewrite] at normalized
  exact normalized

/-- A zero matching component loses the entire teacher energy plus the feature energy. -/
theorem zero_matching_exact_error (χ : C → ℝ) (f : Z → C → E) (v : Z → E)
    (sign : ∀ s, χ s ^ 2 = 1) (zeroMatch : matchingEnergy χ f = 0) :
    alignment f (teacher χ v) = 0 ∧
      squaredError f (teacher χ v) = featureEnergy f + amplitudeEnergy v := by
  have h := alignment_abs_le_matching_energy χ f v
  rw [zeroMatch, Real.sqrt_zero, zero_mul] at h
  have a := abs_eq_zero.mp (le_antisymm h (abs_nonneg _))
  refine ⟨a, ?_⟩
  rw [squared_error_expansion, sign_teacher_energy _ _ sign, a, mul_zero, sub_zero]

/-- The zero-feature witness attains the unit normalized error when the teacher is nonzero. -/
theorem zero_feature_attains_unit_error (χ : C → ℝ) (v : Z → E)
    (sign : ∀ s, χ s ^ 2 = 1) (teacherPositive : 0 < amplitudeEnergy v) :
    matchingEnergy χ (fun (_ : Z) (_ : C) => (0 : E)) = 0 ∧
      squaredError (fun _ _ => (0 : E)) (teacher χ v) / amplitudeEnergy v = 1 := by
  have z : matchingEnergy χ (fun (_ : Z) (_ : C) => (0 : E)) = 0 := by
    simp [matchingEnergy, coefficient, amplitudeEnergy, average]
  refine ⟨z, ?_⟩
  rw [(zero_matching_exact_error χ (fun _ _ => (0 : E)) v sign z).2]
  simp [featureEnergy, average, ne_of_gt teacherPositive]

omit [Nonempty C] in
/-- Equal energies allow both unit rows and a common zero-row guard. -/
theorem equal_energy_r2_is_twice_alignment (f t : Z → C → E)
    (same : featureEnergy f = featureEnergy t) (positive : 0 < featureEnergy t) :
    finiteR2 f t = 2 * alignment f t / featureEnergy t - 1 := by
  rw [finiteR2, squared_error_expansion, same, sub_div, add_div, div_self (ne_of_gt positive)]
  ring

omit [Nonempty C] in
/-- With unit mean feature and teacher energies the score is exactly twice mean alignment minus one. -/
theorem unit_energy_r2 (f t : Z → C → E) (hf : featureEnergy f = 1) (ht : featureEnergy t = 1) :
    finiteR2 f t = 2 * alignment f t - 1 := by
  rw [equal_energy_r2_is_twice_alignment f t (hf.trans ht.symm) (by rw [ht]; norm_num), ht, div_one]

/-- Pointwise unit normalization gives the same identity on a nonempty finite census. -/
theorem pointwise_unit_feature_r2 [Nonempty Z] (f t : Z → C → E)
    (hf : ∀ z s, ‖f z s‖ = 1) (ht : ∀ z s, ‖t z s‖ = 1) :
    finiteR2 f t = 2 * alignment f t - 1 := by
  apply unit_energy_r2
  · simp only [featureEnergy, hf, one_pow, average_const]
  · simp only [featureEnergy, ht, one_pow, average_const]

/-- A coordinate block cannot exceed the same coefficient's full channel energy. -/
theorem coordinate_block_energy_le_channel {D : Type*} [Fintype D] (u : Z → D → ℝ) (block : Finset D) :
    average (fun z => ∑ i ∈ block, (u z i) ^ 2) ≤ average (fun z => ∑ i, (u z i) ^ 2) := by
  exact average_le fun z =>
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun i _ _ => sq_nonneg (u z i))

/-- An upper bound on matching energy safely weakens the direct error certificate. -/
theorem block_error_lower_bound_from_channel_budget (χ : C → ℝ) (f : Z → C → E) (v : Z → E) (B : ℝ)
    (sign : ∀ s, χ s ^ 2 = 1) (upper : matchingEnergy χ f ≤ B) :
    amplitudeEnergy v - 2 * (Real.sqrt B * Real.sqrt (amplitudeEnergy v)) ≤
      squaredError f (teacher χ v) := by
  have h := alignment_abs_le_matching_energy χ f v
  have s := mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt upper) (Real.sqrt_nonneg (amplitudeEnergy v))
  have signed := (le_abs_self (alignment f (teacher χ v))).trans (h.trans s)
  rw [squared_error_expansion, sign_teacher_energy _ _ sign]
  linarith [feature_nonneg f]

/-- When the full matching-channel budget is weak, it also gives the normalized squared bound. -/
theorem weak_channel_budget_normalized_error (χ : C → ℝ) (f : Z → C → E) (v : Z → E) (B : ℝ)
    (sign : ∀ s, χ s ^ 2 = 1) (teacherPositive : 0 < amplitudeEnergy v)
    (upper : matchingEnergy χ f ≤ B) (weak : B ≤ amplitudeEnergy v) :
    (1 - Real.sqrt (B / amplitudeEnergy v)) ^ 2 ≤
      squaredError f (teacher χ v) / amplitudeEnergy v := by
  have ratio := div_le_div_of_nonneg_right upper teacherPositive.le
  have small : B / amplitudeEnergy v ≤ 1 :=
    (div_le_iff₀ teacherPositive).2 (by simpa only [one_mul] using weak)
  have rootSmall : Real.sqrt (B / amplitudeEnergy v) ≤ 1 := by
    simpa only [Real.sqrt_one] using Real.sqrt_le_sqrt small
  have ordered := sub_le_sub_left (Real.sqrt_le_sqrt ratio) 1
  have squares := pow_le_pow_left₀ (sub_nonneg.mpr rootSmall) ordered 2
  have residual : 0 ≤ residualEnergy χ f / amplitudeEnergy v :=
    div_nonneg (feature_nonneg _) teacherPositive.le
  exact squares.trans <| (le_add_of_nonneg_left residual).trans
    (normalized_error_retains_other_modes χ f v sign teacherPositive)

end KAM.NormalizedWalshFactorBound
