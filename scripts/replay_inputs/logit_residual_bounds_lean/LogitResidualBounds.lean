import AdditiveLogitInteraction
import Mathlib.Tactic.Abel

/-! A finite softmax loss envelope and winner test for nonadditive residual logits. -/

namespace KAM.LogitResidualBounds

open KAM.AdditiveLogitInteraction
open scoped BigOperators

def centeredResidual {ι : Type*} (r : ι → ℝ) (gold : ι) : ι → ℝ :=
  fun j => r j - r gold

noncomputable def factorialContrast {ι : Type*} [Fintype ι]
    (x00 x10 x01 x11 : ι → ℝ) (gold : ι) : ℝ :=
  nll x10 gold + nll x01 gold - nll x00 gold - nll x11 gold

def additiveCounterfactual {ι : Type*} (x00 x10 x01 : ι → ℝ) : ι → ℝ :=
  x10 + x01 - x00

private theorem positive_exponential_mean {ι : Type*} [Fintype ι] [Nonempty ι]
    (x r : ι → ℝ) : 0 < mean x (fun j => Real.exp (r j)) := by
  exact Finset.sum_pos (fun j _ => mul_pos (div_pos (Real.exp_pos _) (partition_positive x))
    (Real.exp_pos _)) Finset.univ_nonempty

private theorem centered_exponential_mean {ι : Type*} [Fintype ι]
    (x r : ι → ℝ) (gold : ι) :
    mean x (fun j => Real.exp (centeredResidual r gold j)) =
      mean x (fun j => Real.exp (r j)) / Real.exp (r gold) := by
  simp only [mean, centeredResidual, Real.exp_sub, ← mul_div_assoc, Finset.sum_div]

theorem exact_nll_residual {ι : Type*} [Fintype ι] [Nonempty ι]
    (x r : ι → ℝ) (gold : ι) :
    nll (x+r) gold - nll x gold =
      Real.log (mean x (fun j => Real.exp (centeredResidual r gold j))) := by
  have hz := ne_of_gt (partition_positive x)
  have hr := ne_of_gt (positive_exponential_mean x r)
  rw [centered_exponential_mean, Real.log_div hr (Real.exp_ne_zero _), Real.log_exp]
  simp only [nll, shift_partition_by_baseline_mean, Real.log_mul hz hr, Pi.add_apply]
  ring

theorem nll_common_shift_invariant {ι : Type*} [Fintype ι] [Nonempty ι]
    (x : ι → ℝ) (gold : ι) (c : ℝ) : nll (x + fun _ => c) gold = nll x gold := by
  have h := exact_nll_residual x (fun _ => c) gold
  simp only [centeredResidual, sub_self, Real.exp_zero, normalized_baseline_mass, Real.log_one, sub_eq_zero] at h
  exact h

theorem factorial_independent_common_shifts_invariant {ι : Type*} [Fintype ι] [Nonempty ι]
    (x00 x10 x01 x11 : ι → ℝ) (gold : ι) (c00 c10 c01 c11 : ℝ) :
    factorialContrast (x00 + fun _ => c00) (x10 + fun _ => c10) (x01 + fun _ => c01)
      (x11 + fun _ => c11) gold = factorialContrast x00 x10 x01 x11 gold := by
  simp only [factorialContrast, nll_common_shift_invariant]

theorem centered_factorial_residual_gauge_invariant {ι : Type*}
    (x00 x10 x01 x11 : ι → ℝ) (gold : ι) (c00 c10 c01 c11 : ℝ) :
    centeredResidual ((x11 + fun _ => c11) -
      additiveCounterfactual (x00 + fun _ => c00) (x10 + fun _ => c10) (x01 + fun _ => c01)) gold =
    centeredResidual (x11 - additiveCounterfactual x00 x10 x01) gold := by
  funext j
  simp only [centeredResidual, additiveCounterfactual, Pi.add_apply, Pi.sub_apply]
  ring


private theorem exponential_mean_envelope {ι : Type*} [Fintype ι] [Nonempty ι]
    (x r : ι → ℝ) {lo hi : ℝ} (lower : ∀ j, lo ≤ r j) (upper : ∀ j, r j ≤ hi) :
    Real.exp lo ≤ mean x (fun j => Real.exp (r j)) ∧
      mean x (fun j => Real.exp (r j)) ≤ Real.exp hi := by
  have massOne : (∑ j, Real.exp (x j) / partition x) = 1 := by
    simpa only [mean, mul_one] using normalized_baseline_mass x
  have fixed (v : ℝ) : (∑ j, (Real.exp (x j) / partition x) * v) = v := by
    rw [← Finset.sum_mul, massOne, one_mul]
  have nonneg (j : ι) : 0 ≤ Real.exp (x j) / partition x :=
    (div_pos (Real.exp_pos _) (partition_positive x)).le
  constructor
  · rw [← fixed (Real.exp lo)]
    exact Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (lower j)) (nonneg j))
  · rw [← fixed (Real.exp hi)]
    exact Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (upper j)) (nonneg j))

theorem gold_centered_nll_envelope {ι : Type*} [Fintype ι] [Nonempty ι]
    (x r : ι → ℝ) (gold : ι) {lo hi : ℝ}
    (lower : ∀ j, lo ≤ centeredResidual r gold j) (upper : ∀ j, centeredResidual r gold j ≤ hi) :
    lo ≤ nll (x+r) gold - nll x gold ∧ nll (x+r) gold - nll x gold ≤ hi := by
  rw [exact_nll_residual]
  obtain ⟨a,b⟩ := exponential_mean_envelope x (centeredResidual r gold) lower upper
  have low := Real.log_le_log (Real.exp_pos lo) a
  have high := Real.log_le_log (positive_exponential_mean x (centeredResidual r gold)) b
  simpa only [Real.log_exp] using And.intro low high

theorem strict_gold_centered_nll_envelope {ι : Type*} [Fintype ι] [Nonempty ι]
    (x r : ι → ℝ) (gold : ι) {lo hi : ℝ}
    (lower : ∀ j, lo ≤ centeredResidual r gold j) (upper : ∀ j, centeredResidual r gold j ≤ hi)
    (lower_witness : ∃ j, lo < centeredResidual r gold j)
    (upper_witness : ∃ j, centeredResidual r gold j < hi) :
    lo < nll (x+r) gold - nll x gold ∧ nll (x+r) gold - nll x gold < hi := by
  let p : ι → ℝ := fun j => Real.exp (x j) / partition x
  have positive (j : ι) : 0 < p j := div_pos (Real.exp_pos _) (partition_positive x)
  have massOne : (∑ j, p j) = 1 := by
    simpa only [mean, mul_one, p] using normalized_baseline_mass x
  have fixed (v : ℝ) : (∑ j, p j * v) = v := by
    rw [← Finset.sum_mul, massOne, one_mul]
  have a : Real.exp lo < mean x (fun j => Real.exp (centeredResidual r gold j)) := by
    change Real.exp lo < ∑ j, p j * Real.exp (centeredResidual r gold j)
    rw [← fixed (Real.exp lo)]
    refine Finset.sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (lower j))
      (positive j).le) ?_
    obtain ⟨j, hj⟩ := lower_witness
    exact ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left (Real.exp_lt_exp.mpr hj) (positive j)⟩
  have b : mean x (fun j => Real.exp (centeredResidual r gold j)) < Real.exp hi := by
    change (∑ j, p j * Real.exp (centeredResidual r gold j)) < Real.exp hi
    rw [← fixed (Real.exp hi)]
    refine Finset.sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (upper j))
      (positive j).le) ?_
    obtain ⟨j, hj⟩ := upper_witness
    exact ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left (Real.exp_lt_exp.mpr hj) (positive j)⟩
  rw [exact_nll_residual]
  have low := Real.log_lt_log (Real.exp_pos lo) a
  have high := Real.log_lt_log (positive_exponential_mean x (centeredResidual r gold)) b
  simpa only [Real.log_exp] using And.intro low high


theorem absolute_nll_residual_bound {ι : Type*} [Fintype ι] [Nonempty ι]
    (x r : ι → ℝ) (gold : ι) {ε : ℝ} (d : ∀ j, |centeredResidual r gold j| ≤ ε) :
    |nll (x+r) gold - nll x gold| ≤ ε := by
  exact abs_le.mpr (gold_centered_nll_envelope x r gold
    (fun j => (abs_le.mp (d j)).1) (fun j => (abs_le.mp (d j)).2))

theorem strict_winner_iff_pairwise_residual_margin {ι : Type*}
    (x r : ι → ℝ) (gold : ι) :
    StrictWinner (x+r) gold ↔ ∀ j, j ≠ gold → centeredResidual r gold j < x gold - x j := by
  simp only [StrictWinner, Pi.add_apply, centeredResidual]
  constructor
  · intro h j hj
    linarith [h j hj]
  · intro h j hj
    linarith [h j hj]

theorem strict_winner_preserved_under_margin_budget {ι : Type*}
    (x r : ι → ℝ) (gold : ι) {ε : ℝ}
    (d : ∀ j, j ≠ gold → |centeredResidual r gold j| ≤ ε)
    (m : ∀ j, j ≠ gold → ε < x gold - x j) : StrictWinner (x+r) gold := by
  exact (strict_winner_iff_pairwise_residual_margin x r gold).2
    (fun j hj => ((abs_le.mp (d j hj)).2).trans_lt (m j hj))

theorem additive_counterfactual_matches_additive_increments {ι : Type*} [Fintype ι]
    (x00 x10 x01 : ι → ℝ) (gold : ι) :
    factorialContrast x00 x10 x01 (additiveCounterfactual x00 x10 x01) gold =
      lossInteraction x00 (x10-x00) (x01-x00) gold := by
  have a : x00 + (x10-x00) = x10 := by abel
  have b : x00 + (x01-x00) = x01 := by abel
  have both : x00 + (x10-x00) + (x01-x00) = additiveCounterfactual x00 x10 x01 := by
    unfold additiveCounterfactual
    abel
  rw [lossInteraction, both, a, b]
  rfl

theorem factorial_contrast_residual_decomposition {ι : Type*} [Fintype ι]
    (x00 x10 x01 x11 : ι → ℝ) (gold : ι) :
    factorialContrast x00 x10 x01 x11 gold =
      factorialContrast x00 x10 x01 (additiveCounterfactual x00 x10 x01) gold +
        (nll (additiveCounterfactual x00 x10 x01) gold - nll x11 gold) := by
  unfold factorialContrast
  ring

theorem factorial_correction_envelope {ι : Type*} [Fintype ι] [Nonempty ι]
    (x00 x10 x01 x11 : ι → ℝ) (gold : ι) {lo hi : ℝ}
    (lower : ∀ j, lo ≤ centeredResidual (x11-additiveCounterfactual x00 x10 x01) gold j)
    (upper : ∀ j, centeredResidual (x11-additiveCounterfactual x00 x10 x01) gold j ≤ hi) :
    -hi ≤ factorialContrast x00 x10 x01 x11 gold -
      factorialContrast x00 x10 x01 (additiveCounterfactual x00 x10 x01) gold ∧
    factorialContrast x00 x10 x01 x11 gold -
      factorialContrast x00 x10 x01 (additiveCounterfactual x00 x10 x01) gold ≤ -lo := by
  obtain ⟨a,b⟩ := gold_centered_nll_envelope (additiveCounterfactual x00 x10 x01)
    (x11-additiveCounterfactual x00 x10 x01) gold lower upper
  have self : additiveCounterfactual x00 x10 x01 + (x11 - additiveCounterfactual x00 x10 x01) = x11 := by abel
  rw [self] at a b
  rw [factorial_contrast_residual_decomposition]
  constructor <;> linarith

private theorem two_class_exact_loss (d p : ℝ) (p0 : 0 < p) (p1 : p < 1) :
    nll ((![Real.log (1-p), Real.log p] : Fin 2 → ℝ) + ![0,d]) 0 -
      nll (![Real.log (1-p), Real.log p] : Fin 2 → ℝ) 0 =
      Real.log ((1-p) + p * Real.exp d) := by
  have rest : 0 < 1-p := sub_pos.mpr p1
  rw [exact_nll_residual]
  congr 1
  norm_num [mean, partition, centeredResidual, Fin.sum_univ_two, Real.exp_log rest, Real.exp_log p0]

/-- Every interior loss change is realized for a two-class residual whose centered endpoints are 0 and d. -/
theorem two_class_envelope_sharp {c d : ℝ} (c0 : 0 < c) (cd : c < d) :
    ∃ x : Fin 2 → ℝ,
      nll (x + ![0,d]) 0 - nll x 0 = c := by
  have ec : 1 < Real.exp c := by simpa only [Real.exp_zero] using Real.exp_lt_exp.mpr c0
  have dc : Real.exp c < Real.exp d := Real.exp_lt_exp.mpr cd
  have den : 0 < Real.exp d - 1 := sub_pos.mpr (ec.trans dc)
  let p := (Real.exp c - 1) / (Real.exp d-1)
  have p0 : 0 < p := div_pos (sub_pos.mpr ec) den
  have p1 : p < 1 := (div_lt_one den).2 (sub_lt_sub_right dc 1)
  refine ⟨![Real.log (1-p), Real.log p], ?_⟩
  rw [two_class_exact_loss d p p0 p1]
  have inside : (1-p) + p * Real.exp d = Real.exp c := by
    dsimp [p]
    field_simp
    ring
  rw [inside, Real.log_exp]


end KAM.LogitResidualBounds
