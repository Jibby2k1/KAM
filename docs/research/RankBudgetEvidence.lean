import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Prod
import Mathlib.Tactic.NormNum

/-!
## Pairwise evidence rank and a hard shortlist

Count twice the pairwise rank credit, so a tie contributes one. Missed
annotated evidence loses at least a tie against every selected background
key. A comparison against a smaller foil set need not see those keys.
-/

namespace KAM.RankBudgetEvidence

open scoped BigOperators

variable {Key Score : Type*} [LinearOrder Score]

/-- Twice the loss for one evidence-versus-background score comparison. -/
def twiceLoss (evidence background : Score) : ℕ :=
  if evidence < background then 2 else if evidence = background then 1 else 0

/-- Twice the credit for one evidence-versus-background score comparison. -/
def twiceCredit (evidence background : Score) : ℕ := twiceLoss background evidence

/-- Twice the AUC numerator. The denominator is twice the number of pairs. -/
def rankCredit (evidence background : Finset Key) (score : Key → Score) : ℕ :=
  ∑ p ∈ evidence ×ˢ background, twiceCredit (score p.1) (score p.2)

def rankLoss (evidence background : Finset Key) (score : Key → Score) : ℕ :=
  ∑ p ∈ evidence ×ˢ background, twiceLoss (score p.1) (score p.2)

theorem twiceCredit_add_loss (evidence background : Score) :
    twiceCredit evidence background + twiceLoss evidence background = 2 := by
  rcases lt_trichotomy evidence background with h | h | h
  · simp [twiceCredit, twiceLoss, h, h.not_gt, h.ne']
  · simp [twiceCredit, twiceLoss, h]
  · simp [twiceCredit, twiceLoss, h, h.not_gt, h.ne']

theorem rankCredit_add_loss (evidence background : Finset Key) (score : Key → Score) :
    rankCredit evidence background score + rankLoss evidence background score =
      2 * evidence.card * background.card := by
  rw [rankCredit, rankLoss, ← Finset.sum_add_distrib]
  simp [twiceCredit_add_loss, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]

variable [DecidableEq Key]

/-- Every omitted evidence key pays at least one half loss per selected background key. -/
theorem omitted_evidence_rank_loss
    (evidence background keep : Finset Key) (score : Key → Score)
    (cut : ∀ g ∈ evidence, g ∉ keep → ∀ b ∈ background ∩ keep, score g ≤ score b) :
    (evidence \ keep).card * (background ∩ keep).card ≤ rankLoss evidence background score := by
  let charged := (evidence \ keep) ×ˢ (background ∩ keep)
  have subset : charged ⊆ evidence ×ˢ background := by
    intro p hp
    obtain ⟨hg, hb⟩ := Finset.mem_product.mp hp
    exact Finset.mem_product.mpr ⟨(Finset.mem_sdiff.mp hg).1, (Finset.mem_inter.mp hb).1⟩
  calc
    _ = ∑ p ∈ charged, (1 : ℕ) := by simp [charged]
    _ ≤ ∑ p ∈ charged, twiceLoss (score p.1) (score p.2) := by
      apply Finset.sum_le_sum
      intro p hp
      obtain ⟨hg, hb⟩ := Finset.mem_product.mp hp
      have hbnd := cut p.1 (Finset.mem_sdiff.mp hg).1 (Finset.mem_sdiff.mp hg).2 p.2 hb
      rcases lt_or_eq_of_le hbnd with h | h
      · simp [twiceLoss, h]
      · simp [twiceLoss, h]
    _ ≤ rankLoss evidence background score := by
      unfold rankLoss
      exact Finset.sum_le_sum_of_subset_of_nonneg subset (fun _ _ _ => Nat.zero_le _)

/-- The loss is a full unit per pair when the cutoff is strict. -/
theorem omitted_evidence_strict_rank_loss
    (evidence background keep : Finset Key) (score : Key → Score)
    (cut : ∀ g ∈ evidence, g ∉ keep → ∀ b ∈ background ∩ keep, score g < score b) :
    2 * (evidence \ keep).card * (background ∩ keep).card ≤ rankLoss evidence background score := by
  let charged := (evidence \ keep) ×ˢ (background ∩ keep)
  have subset : charged ⊆ evidence ×ˢ background := by
    intro p hp
    obtain ⟨hg, hb⟩ := Finset.mem_product.mp hp
    exact Finset.mem_product.mpr ⟨(Finset.mem_sdiff.mp hg).1, (Finset.mem_inter.mp hb).1⟩
  calc
    _ = ∑ p ∈ charged, (2 : ℕ) := by
      simp [charged, Nat.mul_left_comm, Nat.mul_comm]
    _ ≤ ∑ p ∈ charged, twiceLoss (score p.1) (score p.2) := by
      apply Finset.sum_le_sum
      intro p hp
      obtain ⟨hg, hb⟩ := Finset.mem_product.mp hp
      have hbnd := cut p.1 (Finset.mem_sdiff.mp hg).1 (Finset.mem_sdiff.mp hg).2 p.2 hb
      simp [twiceLoss, hbnd]
    _ ≤ rankLoss evidence background score := by
      unfold rankLoss
      exact Finset.sum_le_sum_of_subset_of_nonneg subset (fun _ _ _ => Nat.zero_le _)

/-- If the whole shortlist is background, sufficiently good all-background rank forces an evidence hit. -/
theorem all_background_credit_forces_hit
    (evidence background keep : Finset Key) (score : Key → Score)
    (covered : keep ⊆ evidence ∪ background)
    (cut : ∀ g ∈ evidence, g ∉ keep → ∀ b ∈ background ∩ keep, score g ≤ score b)
    (high_credit : 2 * evidence.card * background.card <
      rankCredit evidence background score + evidence.card * keep.card) :
    ∃ g ∈ evidence, g ∈ keep := by
  by_contra! no_hit
  have no_evidence_kept : evidence \ keep = evidence := by
    ext g
    exact Finset.mem_sdiff.trans ⟨And.left, fun hg => ⟨hg, no_hit g hg⟩⟩
  have kept_background : background ∩ keep = keep := by
    ext b
    rw [Finset.mem_inter]
    refine ⟨And.right, fun hk => ⟨?_, hk⟩⟩
    rcases Finset.mem_union.mp (covered hk) with hb | hb
    · exact (no_hit b hb hk).elim
    · exact hb
  have charge := omitted_evidence_rank_loss evidence background keep score cut
  rw [no_evidence_kept, kept_background] at charge
  have total := rankCredit_add_loss evidence background score
  omega

/-- One gold key beats every compared foil key, while four unmeasured keys fill the true shortlist. -/
theorem perfect_foil_rank_allows_missed_top_four :
    let evidence : Finset ℕ := {0}
    let foil : Finset ℕ := {1}
    let keep : Finset ℕ := {2, 3, 4, 5}
    let score : ℕ → ℤ := fun key => if key = 0 then 1 else if key = 1 then 0 else 2
    rankCredit evidence foil score = 2 ∧ (evidence ∩ keep).card = 0 ∧ keep.card = 4 ∧
      (∀ b ∈ keep, score 0 < score b ∧ score 1 < score b) := by
  norm_num [rankCredit, twiceCredit, twiceLoss]

section ArticleOffsets

variable {I : Type*}

/-- A common strictly increasing score transformation preserves all within-article pair credits. -/
theorem rankCredit_strictMono {S T : Type*} [LinearOrder S] [LinearOrder T]
    (evidence null : Finset I) (score : I → S) (transform : S → T) (monotone : StrictMono transform) :
    rankCredit evidence null (fun i => transform (score i)) = rankCredit evidence null score := by
  simp [rankCredit, twiceCredit, twiceLoss, monotone.lt_iff_lt, monotone.injective.eq_iff]

/-- Moving all article scores by δ is equivalent to moving the foil threshold by −δ. -/
theorem twiceCredit_integer_shift (x threshold δ : ℤ) :
    twiceCredit (x + δ) threshold = twiceCredit x (threshold - δ) := by
  have less : threshold < x + δ ↔ threshold - δ < x := by omega
  have eq : threshold = x + δ ↔ threshold - δ = x := by omega
  simp [twiceCredit, twiceLoss, less, eq]

def thresholdRank (keys : Finset I) (score : I → ℤ) (threshold : ℤ) : ℚ :=
  (∑ i ∈ keys, (twiceCredit (score i) threshold : ℚ)) / (2 * (keys.card : ℚ))

/-- Evidence-to-foil AUC minus null-to-the-same-foil AUC. -/
def crossArticleContrast (evidence null foil : Finset I) (article other : I → ℤ) : ℚ :=
  (∑ f ∈ foil, (thresholdRank evidence article (other f) - thresholdRank null article (other f))) /
    (foil.card : ℚ)

/-- Threshold-wise dominance of evidence is sufficient for nonnegative contrast under every article offset. -/
theorem crossArticleContrast_nonnegative_of_dominance
    (evidence null foil : Finset I) (article other : I → ℤ)
    (dominance : ∀ threshold, thresholdRank null article threshold ≤ thresholdRank evidence article threshold)
    (δ : ℤ) :
    0 ≤ crossArticleContrast evidence null foil (fun i => article i + δ) other := by
  unfold crossArticleContrast
  apply div_nonneg
  · apply Finset.sum_nonneg
    intro f _
    apply sub_nonneg.mpr
    simpa only [thresholdRank, twiceCredit_integer_shift] using dominance (other f - δ)
  · positivity

/-- A pure article-wide shift reverses the cross-article contrast while leaving the direct rank fixed. -/
theorem same_article_control_offset_reversal :
    let evidence : Finset ℕ := {0, 1}
    let null : Finset ℕ := {2, 3}
    let foil : Finset ℕ := {4}
    let score : ℕ → ℤ := fun key => if key = 0 then 0 else if key = 1 then 6 else if key = 2 then 2 else 4
    let early := fun i => score i - 1
    let late := fun i => score i - 5
    crossArticleContrast evidence null foil early (fun _ => 0) = -(1 / 2 : ℚ) ∧
      crossArticleContrast evidence null foil late (fun _ => 0) = (1 / 2 : ℚ) ∧
      rankCredit evidence null early = 4 ∧ rankCredit evidence null late = 4 := by
  norm_num [crossArticleContrast, thresholdRank, rankCredit, twiceCredit, twiceLoss]
  decide

end ArticleOffsets

#print axioms rankCredit_add_loss
#print axioms omitted_evidence_rank_loss
#print axioms omitted_evidence_strict_rank_loss
#print axioms all_background_credit_forces_hit
#print axioms perfect_foil_rank_allows_missed_top_four

#print axioms rankCredit_strictMono
#print axioms twiceCredit_integer_shift
#print axioms crossArticleContrast_nonnegative_of_dominance
#print axioms same_article_control_offset_reversal

end KAM.RankBudgetEvidence
