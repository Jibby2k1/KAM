import Mathlib.Probability.Moments.SubGaussian
import Mathlib.MeasureTheory.Measure.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-!
### Generalization of selection among a locked finite set of policies

Each draw contributes one bounded loss, which may already average repeated
views or fixed seeds of the same question family. For each policy, the draws
are independent and have the same expected loss. Losses between different
policies may be arbitrarily paired on the same draw. The finite candidate
set and fitted models are fixed before validation.
-/

namespace KAM.ValidationSelection

open MeasureTheory ProbabilityTheory
open scoped BigOperators NNReal

variable {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}

noncomputable def empirical (loss : Fin n → Ω → ℝ) (sample : Ω) : ℝ :=
  (∑ i, loss i sample) / n

/-- Mean loss on independent bounded validation draws has the two-sided Hoeffding bound. -/
theorem validation_loss_deviation (μ : Measure Ω) [IsProbabilityMeasure μ] (positive : 0 < n)
    (loss : Fin n → Ω → ℝ) (risk : ℝ)
    (measurable : ∀ i, AEMeasurable (loss i) μ) (independent : iIndepFun loss μ)
    (bounded : ∀ i, ∀ᵐ ω ∂μ, loss i ω ∈ Set.Icc (0 : ℝ) 1)
    (means : ∀ i, (∫ ω, loss i ω ∂μ) = risk) (ε : ℝ) (error : 0 ≤ ε) :
    μ.real {ω | ε ≤ |empirical loss ω - risk|} ≤ 2 * Real.exp (-2 * n * ε ^ 2) := by
  have hn : (0 : ℝ) < n := by exact_mod_cast positive
  let centered : Fin n → Ω → ℝ := fun i ω => loss i ω - risk
  have centeredIndependent : iIndepFun centered μ :=
    independent.comp (fun _ (x : ℝ) => x - risk) (fun _ => measurable_id.sub_const _)
  have centeredMGF (i : Fin n) : HasSubgaussianMGF (centered i) (1 / 4) μ := by
    have h := hasSubgaussianMGF_of_mem_Icc (measurable i) (bounded i)
    rw [show (∫ ω, loss i ω ∂μ) = risk from means i] at h
    convert h using 1
    norm_num
  have signedSum (sample : Ω) : empirical loss sample - risk = (∑ i, centered i sample) / n := by
    simp only [empirical, centered, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    field_simp [hn.ne']
  have tail (values : Fin n → Ω → ℝ) (indep : iIndepFun values μ)
      (subG : ∀ i, HasSubgaussianMGF (values i) (1 / 4) μ) :
      μ.real {ω | (n : ℝ) * ε ≤ ∑ i, values i ω} ≤ Real.exp (-2 * n * ε ^ 2) := by
    have bound := HasSubgaussianMGF.measure_sum_ge_le_of_iIndepFun indep
      (s := Finset.univ) (c := fun _ => (1 / 4 : ℝ≥0)) (fun i _ => subG i)
      (mul_nonneg hn.le error)
    have total : ((↑(∑ _i : Fin n, (1 / 4 : ℝ≥0))) : ℝ) = (n : ℝ) / 4 := by
      simp [nsmul_eq_mul, div_eq_mul_inv]
    rw [total] at bound
    convert bound using 1
    congr 1
    field_simp [hn.ne']
    ring
  let high : Set Ω := {ω | (n : ℝ) * ε ≤ ∑ i, centered i ω}
  let low : Set Ω := {ω | (n : ℝ) * ε ≤ ∑ i, -(centered i ω)}
  have hi : μ.real high ≤ Real.exp (-2 * n * ε ^ 2) := tail centered centeredIndependent centeredMGF
  have lo : μ.real low ≤ Real.exp (-2 * n * ε ^ 2) :=
    tail (fun i ω => -(centered i ω))
      (centeredIndependent.comp (fun _ (x : ℝ) => -x) (fun _ => measurable_neg))
      (fun i => (centeredMGF i).neg)
  have covered : {ω | ε ≤ |empirical loss ω - risk|} ⊆ high ∪ low := by
    intro sample h
    change ε ≤ |empirical loss sample - risk| at h
    rw [signedSum sample] at h
    rcases le_abs.mp h with upper | lower
    · left
      change (n : ℝ) * ε ≤ ∑ i, centered i sample
      rw [mul_comm]
      exact (le_div_iff₀ hn).mp upper
    · right
      change (n : ℝ) * ε ≤ ∑ i, -(centered i sample)
      rw [Finset.sum_neg_distrib, mul_comm]
      exact (le_div_iff₀ hn).mp (by simpa only [neg_div] using lower)
  calc
    _ ≤ μ.real (high ∪ low) := measureReal_mono covered
    _ ≤ μ.real high + μ.real low := measureReal_union_le _ _
    _ ≤ _ := by linarith

/-- On a uniform validation event, even a validation-dependent selection has bounded regret. -/
theorem selected_regret {Policy : Type*} (estimated risk : Policy → ℝ)
    (selected reference : Policy) (fitError shift : ℝ)
    (empirical_order : estimated selected ≤ estimated reference)
    (fit : ∀ p, |estimated p - risk p| ≤ fitError)
    (target : Policy → ℝ) (drift : ∀ p, |target p - risk p| ≤ shift) :
    target selected ≤ target reference + 2 * (fitError + shift) := by
  have h1 := abs_le.mp (fit selected)
  have h2 := abs_le.mp (fit reference)
  have h3 := abs_le.mp (drift selected)
  have h4 := abs_le.mp (drift reference)
  linarith

/-- A finite locked grid can reuse the same independent validation families for all policies. -/
theorem finite_grid_selection_with_shift {Policy : Type*} [Fintype Policy]
    (μ : Measure Ω) [IsProbabilityMeasure μ] (positive : 0 < n)
    (loss : Policy → Fin n → Ω → ℝ) (risk target : Policy → ℝ)
    (measurable : ∀ p i, AEMeasurable (loss p i) μ) (independent : ∀ p, iIndepFun (loss p) μ)
    (bounded : ∀ p i, ∀ᵐ ω ∂μ, loss p i ω ∈ Set.Icc (0 : ℝ) 1)
    (means : ∀ p i, (∫ ω, loss p i ω ∂μ) = risk p)
    (choose : Ω → Policy) (comparator : Policy)
    (empirical_order : ∀ ω, empirical (loss (choose ω)) ω ≤ empirical (loss comparator) ω)
    (ε shift : ℝ) (error : 0 ≤ ε) (drift : ∀ p, |target p - risk p| ≤ shift) :
    μ.real {ω | target comparator + 2 * (ε + shift) < target (choose ω)} ≤
      2 * (Fintype.card Policy : ℝ) * Real.exp (-2 * n * ε ^ 2) := by
  let bad (p : Policy) : Set Ω := {ω | ε ≤ |empirical (loss p) ω - risk p|}
  have cover : {ω | target comparator + 2 * (ε + shift) < target (choose ω)} ⊆ ⋃ p, bad p := by
    intro ω excess
    by_contra noBad
    have fit (p : Policy) : |empirical (loss p) ω - risk p| ≤ ε := by
      apply le_of_lt
      apply lt_of_not_ge
      intro away
      exact noBad (Set.mem_iUnion.mpr ⟨p, away⟩)
    have safe := selected_regret (fun p => empirical (loss p) ω) risk (choose ω) comparator
      ε shift (empirical_order ω) fit target drift
    exact (not_lt.mpr safe) excess
  calc
    _ ≤ μ.real (⋃ p, bad p) := measureReal_mono cover
    _ ≤ ∑ p, μ.real (bad p) := measureReal_iUnion_fintype_le _
    _ ≤ ∑ _p : Policy, 2 * Real.exp (-2 * n * ε ^ 2) :=
      Finset.sum_le_sum (fun p _ => validation_loss_deviation μ positive (loss p) (risk p)
        (measurable p) (independent p) (bounded p) (means p) ε error)
    _ = _ := by simp [nsmul_eq_mul, mul_left_comm, mul_assoc]

end KAM.ValidationSelection
