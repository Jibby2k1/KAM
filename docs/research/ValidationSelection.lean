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

/-!
### Add-only abstention risk control

The order on policies is increasing conservativeness. Each paper contributes
one nonnegative loss, which may already average the frozen checkpoint outcomes.
The augmented observed total includes a worst-case loss for the held-out paper.
-/

theorem augmented_f1_upper_bounds_total {Paper Policy : Type*} [DecidableEq Paper]
    (papers : Finset Paper) (held : Paper) (member : held ∈ papers)
    (loss : Paper → Policy → ℝ) (chosen : Policy) (cap : ℝ)
    (bounded : loss held chosen ≤ cap) :
    (∑ i ∈ papers, loss i chosen) ≤ (∑ i ∈ papers.erase held, loss i chosen) + cap := by
  rw [← Finset.sum_erase_add papers (fun i => loss i chosen) member]
  exact add_le_add_left bounded _

/-- Under a uniform held-out assignment, averaging leave-one-out loss controls
marginal expected loss. Exchangeability justifies this assignment model. -/
theorem monotone_leave_one_out_risk {Paper Policy : Type*} [DecidableEq Paper] [Preorder Policy]
    (papers : Finset Paper) (nonempty : papers.Nonempty) (loss : Paper → Policy → ℝ) (risk cap : ℝ)
    (selected : Paper → Policy) (fullChoice disabled : Policy)
    (antitoneLoss : ∀ i, Antitone (loss i)) (capLoss : ∀ i ∈ papers, ∀ p, loss i p ≤ cap)
    (fullSafe : (∑ i ∈ papers, loss i fullChoice) ≤ risk * papers.card)
    (fullLeast : ∀ p, (∑ i ∈ papers, loss i p) ≤ risk * papers.card → fullChoice ≤ p)
    (disabledLast : fullChoice ≤ disabled)
    (chosenSafe : ∀ i ∈ papers, selected i = disabled ∨
      (∑ j ∈ papers.erase i, loss j (selected i)) + cap ≤ risk * papers.card) :
    (∑ i ∈ papers, loss i (selected i)) / papers.card ≤ risk := by
  have pointwise (i : Paper) (hi : i ∈ papers) : loss i (selected i) ≤ loss i fullChoice := by
    apply antitoneLoss i
    rcases chosenSafe i hi with fallback | augmented
    · rw [fallback]
      exact disabledLast
    · exact fullLeast _ ((augmented_f1_upper_bounds_total papers i hi loss (selected i) cap (capLoss i hi _)).trans augmented)
  have positive : (0 : ℝ) < papers.card := by
    exact_mod_cast (Finset.card_pos.mpr nonempty)
  apply (div_le_iff₀ positive).mpr
  exact (Finset.sum_le_sum pointwise).trans fullSafe

/-- A worst-case pseudo-observation of one F1 point in normalized units only
fits a one-percent absolute loss budget once at least 99 papers are observed. -/
theorem one_percent_augmented_loss_requires_99_papers (n : ℕ) (observed : ℝ)
    (nonnegative : 0 ≤ observed) (allowed : observed + 1 ≤ ((n : ℝ) + 1) / 100) : 99 ≤ n := by
  have supported : (99 : ℝ) ≤ n := by linarith
  exact_mod_cast supported

/-- Separately adding one worst-case paper per equally weighted stratum has
a reciprocal augmentation floor determined by the total augmented sample. -/
theorem stratified_unit_augmentation_floor {Band : Type*} (bands : Finset Band) (observed : Band → ℕ) :
    (bands.card : ℝ) ^ 2 ≤
      (∑ i ∈ bands, ((observed i : ℝ) + 1)) * ∑ i ∈ bands, (((observed i : ℝ) + 1)⁻¹) := by
  have pos (i : Band) : 0 < (observed i : ℝ) + 1 := by positivity
  have h := Finset.sum_sq_le_sum_mul_sum_of_sq_eq_mul bands
    (r := fun _ => (1 : ℝ)) (f := fun i => (observed i : ℝ) + 1) (g := fun i => ((observed i : ℝ) + 1)⁻¹)
    (fun i _ => (pos i).le) (fun i _ => inv_nonneg.mpr (pos i).le)
    (fun i _ => by rw [mul_inv_cancel₀ (pos i).ne', one_pow])
  simpa using h

/-- Even with zero measured loss, separate augmentation of three equally
weighted bands cannot fit a one-percent mean budget below 297 papers. -/
theorem three_strata_one_percent_requires_297_papers {Band : Type*}
    (bands : Finset Band) (observed : Band → ℕ) (card : bands.card = 3)
    (allowed : (∑ i ∈ bands, (((observed i : ℝ) + 1)⁻¹)) / 3 ≤ 1 / 100) :
    297 ≤ ∑ i ∈ bands, observed i := by
  have floor := stratified_unit_augmentation_floor bands observed
  have sizes : (∑ i ∈ bands, ((observed i : ℝ) + 1)) = ((∑ i ∈ bands, observed i : ℕ) : ℝ) + 3 := by
    simp [Finset.sum_add_distrib, Nat.cast_sum, card]
  rw [card, sizes] at floor
  have limit : (∑ i ∈ bands, (((observed i : ℝ) + 1)⁻¹)) ≤ 3 / 100 := by linarith
  have positive : 0 ≤ ((∑ i ∈ bands, observed i : ℕ) : ℝ) + 3 := by positivity
  have bounded := floor.trans (mul_le_mul_of_nonneg_left limit positive)
  have result : (297 : ℝ) ≤ ((∑ i ∈ bands, observed i : ℕ) : ℝ) := by
    norm_num [Nat.cast_sum] at bounded ⊢
    linarith
  exact_mod_cast result

/-- The score cutoff incurs only the baseline F1 of the supported answers it suppresses. -/
theorem abstention_f1_loss_antitone {Seed : Type*} (seeds : Finset Seed)
    (score f1 : Seed → ℝ) (scoreWeight : Seed → ℝ) (hF1 : ∀ i ∈ seeds, 0 ≤ f1 i)
    (hWeight : ∀ i ∈ seeds, 0 ≤ scoreWeight i) :
    Antitone (fun cutoff : ℝ => ∑ i ∈ seeds, if cutoff ≤ score i then scoreWeight i * f1 i else 0) := by
  intro a b ordered
  apply Finset.sum_le_sum
  intro i hi
  by_cases both : b ≤ score i
  · simp [both, ordered.trans both]
  · by_cases lower : a ≤ score i
    · simpa [both, lower] using mul_nonneg (hWeight i hi) (hF1 i hi)
    · simp [both, lower]

end KAM.ValidationSelection
