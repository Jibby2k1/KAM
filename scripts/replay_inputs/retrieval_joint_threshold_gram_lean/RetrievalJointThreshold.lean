import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Max
import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.RetrievalJointThreshold

variable {X : Type*}

/-- A strict complete cross-product ranking between the two specified key sets. -/
def StrictPairs (A B : Finset X) (s : X → ℝ) : Prop :=
  ∀ a ∈ A, ∀ b ∈ B, s b < s a

/-- The two inclusive margin halfspaces around one inventory threshold. -/
def ThresholdMargin (A B : Finset X) (s : X → ℝ) (t m : ℝ) : Prop :=
  (∀ a ∈ A, t + m ≤ s a) ∧ (∀ b ∈ B, s b ≤ t - m)

/-- One inclusive threshold with side margin m exists precisely at pair gap 2m. -/
theorem threshold_margin_iff_pair_gap (A B : Finset X) (s : X → ℝ) (m : ℝ)
    (hA : A.Nonempty) (hB : B.Nonempty) :
    (∃ t, ThresholdMargin A B s t m) ↔
      ∀ a ∈ A, ∀ b ∈ B, 2 * m ≤ s a - s b := by
  constructor
  · rintro ⟨t, hPos, hNeg⟩ a ha b hb
    linarith [hPos a ha, hNeg b hb]
  · intro h
    obtain ⟨a₀, ha₀, hMin⟩ := Finset.exists_min_image A s hA
    obtain ⟨b₀, hb₀, hMax⟩ := Finset.exists_max_image B s hB
    have hgap := h a₀ ha₀ b₀ hb₀
    refine ⟨(s a₀ + s b₀) / 2, ?_, ?_⟩
    · intro a ha
      linarith [hMin a ha]
    · intro b hb
      linarith [hMax b hb]

/-- Finite strict pairwise feasibility gives a strictly positive side margin. -/
theorem strict_pairs_iff_positive_margin (A B : Finset X) (s : X → ℝ)
    (hA : A.Nonempty) (hB : B.Nonempty) :
    StrictPairs A B s ↔ ∃ m > 0, ∃ t, ThresholdMargin A B s t m := by
  constructor
  · intro h
    obtain ⟨a₀, ha₀, hMin⟩ := Finset.exists_min_image A s hA
    obtain ⟨b₀, hb₀, hMax⟩ := Finset.exists_max_image B s hB
    refine ⟨(s a₀ - s b₀) / 2, by linarith [h a₀ ha₀ b₀ hb₀], ?_⟩
    apply (threshold_margin_iff_pair_gap A B s _ hA hB).mpr
    intro a ha b hb
    linarith [hMin a ha, hMax b hb]
  · rintro ⟨m, hPositive, t, hMargin⟩ a ha b hb
    have h := (threshold_margin_iff_pair_gap A B s m hA hB).mp ⟨t, hMargin⟩
    linarith [h a ha b hb]

/-- All strict comparisons are equivalent to one strict threshold for this inventory. -/
theorem strict_pairs_iff_threshold (A B : Finset X) (s : X → ℝ)
    (hA : A.Nonempty) (hB : B.Nonempty) :
    StrictPairs A B s ↔ ∃ t, (∀ a ∈ A, t < s a) ∧ (∀ b ∈ B, s b < t) := by
  constructor
  · intro h
    obtain ⟨m, hm, t, hPos, hNeg⟩ := (strict_pairs_iff_positive_margin A B s hA hB).mp h
    refine ⟨t, ?_, ?_⟩
    · intro a ha
      linarith [hPos a ha]
    · intro b hb
      linarith [hNeg b hb]
  · rintro ⟨t, hPos, hNeg⟩ a ha b hb
    exact (hNeg b hb).trans (hPos a ha)

variable {D E : Type*}

noncomputable def dot {C : Type*} [Fintype C] (x y : C → ℝ) : ℝ :=
  ∑ i, x i * y i

noncomputable def outer (q : D → ℝ) (k : E → ℝ) : Matrix D E ℝ :=
  fun i j => q i * k j

noncomputable def frobenius [Fintype D] [Fintype E] (A B : Matrix D E ℝ) : ℝ :=
  ∑ i, ∑ j, A i j * B i j

noncomputable def score [Fintype D] [Fintype E] (W : Matrix D E ℝ) (q : D → ℝ) (k : E → ℝ) :
    ℝ := frobenius W (outer q k)

/-- The outer-feature functional is the usual bilinear query–key score. -/
theorem score_is_bilinear [Fintype D] [Fintype E] (W : Matrix D E ℝ)
    (q : D → ℝ) (k : E → ℝ) :
    score W q k = dot q (fun i => dot (W i) k) := by
  unfold score frobenius outer dot
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- A scalar on the single shared weight scales every score together. -/
theorem score_scale [Fintype D] [Fintype E] (c : ℝ) (W : Matrix D E ℝ)
    (q : D → ℝ) (k : E → ℝ) :
    score (c • W) q k = c * score W q k := by
  unfold score frobenius outer
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  simp only [Matrix.smul_apply, smul_eq_mul]
  ring

/-- The Frobenius Gram of rank-one query–key features is a product of two dot products. -/
theorem outer_gram [Fintype D] [Fintype E] (q q' : D → ℝ) (k k' : E → ℝ) :
    frobenius (outer q k) (outer q' k') = dot q q' * dot k k' := by
  unfold frobenius outer dot
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- The same factorization for the query-contrast features used by paired inventories. -/
theorem query_difference_outer_gram [Fintype D] [Fintype E]
    (q₀ q₁ r₀ r₁ : D → ℝ) (k k' : E → ℝ) :
    frobenius (outer (q₀ - q₁) k) (outer (r₀ - r₁) k') =
      dot (q₀ - q₁) (r₀ - r₁) * dot k k' :=
  outer_gram (q₀ - q₁) (r₀ - r₁) k k'

/-- Differences of paired query scores use one signed query feature. -/
theorem score_query_difference [Fintype D] [Fintype E] (W : Matrix D E ℝ)
    (q r : D → ℝ) (k : E → ℝ) :
    score W (q - r) k = score W q k - score W r k := by
  unfold score frobenius outer
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro j _
  simp only [Pi.sub_apply]
  ring

/-- The per-inventory threshold coordinate contributes exactly its group equality term. -/
theorem augmented_threshold_gram {I : Type*} [Fintype I] [DecidableEq I]
    [Fintype D] [Fintype E] (i j : I) (q q' : D → ℝ) (k k' : E → ℝ) :
    frobenius (outer q k) (outer q' k') +
        dot (fun x => if x = i then (-1 : ℝ) else 0) (fun x => if x = j then (-1 : ℝ) else 0) =
      dot q q' * dot k k' + (if i = j then 1 else 0) := by
  rw [outer_gram]
  congr 1
  unfold dot
  rw [Finset.sum_eq_single i]
  · by_cases hij : i = j <;> simp [hij]
  · intro x _ hxi
    simp [hxi]
  · intro hi
    exact (hi (Finset.mem_univ i)).elim

/-- The pair constraint uses the outer product of the query and key differences. -/
theorem score_key_difference [Fintype D] [Fintype E] (W : Matrix D E ℝ)
    (q : D → ℝ) (a b : E → ℝ) :
    score W q (a - b) = score W q a - score W q b := by
  unfold score frobenius outer
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro j _
  simp only [Pi.sub_apply]
  ring

/-- Every strict shared direction has unit side margins after one positive rescaling.
The thresholds are allowed to differ across inventories. -/
theorem shared_direction_iff_rescaled_unit_margin {I : Type*} [Fintype I] [Nonempty I]
    [Fintype D] [Fintype E] (A B : I → Finset X) (q : I → D → ℝ) (k : I → X → E → ℝ)
    (W : Matrix D E ℝ) (hA : ∀ i, (A i).Nonempty) (hB : ∀ i, (B i).Nonempty) :
    (∀ i, StrictPairs (A i) (B i) (fun x => score W (q i) (k i x))) ↔
      ∃ c : ℝ, 0 < c ∧ ∃ t : I → ℝ, ∀ i,
        ThresholdMargin (A i) (B i) (fun x => score (c • W) (q i) (k i x)) (t i) 1 := by
  classical
  constructor
  · intro h
    have loc : ∀ i, ∃ m > 0, ∃ t,
        ThresholdMargin (A i) (B i) (fun x => score W (q i) (k i x)) t m :=
      fun i => (strict_pairs_iff_positive_margin _ _ _ (hA i) (hB i)).mp (h i)
    choose m hm t ht using loc
    obtain ⟨j, _, hMin⟩ := Finset.exists_min_image Finset.univ m Finset.univ_nonempty
    let c := 1 / m j
    have hc : 0 < c := div_pos one_pos (hm j)
    have hu (i : I) : 1 ≤ c * m i := by
      have h := (one_le_div (hm j)).mpr (hMin i (Finset.mem_univ i))
      simpa only [c, div_eq_mul_inv, one_mul, mul_one, mul_comm] using h
    refine ⟨c, hc, (fun i => c * t i), ?_⟩
    intro i
    constructor
    · intro a ha
      simp only [score_scale]
      have h := mul_le_mul_of_nonneg_left ((ht i).1 a ha) hc.le
      linarith only [h, hu i, mul_add c (t i) (m i)]
    · intro b hb
      simp only [score_scale]
      have h := mul_le_mul_of_nonneg_left ((ht i).2 b hb) hc.le
      linarith only [h, hu i, mul_sub c (t i) (m i)]
  · rintro ⟨c, hc, t, ht⟩ i a ha b hb
    have hp := (ht i).1 a ha
    have hn := (ht i).2 b hb
    simp only [score_scale] at hp hn
    by_contra! h
    have hScaled := mul_le_mul_of_nonneg_left h hc.le
    linarith only [hp, hn, hScaled]

/-- Existential form of the certificate for an unrestricted real shared map. -/
theorem exists_shared_direction_iff_unit_margin {I : Type*} [Fintype I] [Nonempty I]
    [Fintype D] [Fintype E] (A B : I → Finset X) (q : I → D → ℝ) (k : I → X → E → ℝ)
    (hA : ∀ i, (A i).Nonempty) (hB : ∀ i, (B i).Nonempty) :
    (∃ W : Matrix D E ℝ, ∀ i, StrictPairs (A i) (B i) (fun x => score W (q i) (k i x))) ↔
      ∃ W : Matrix D E ℝ, ∃ t : I → ℝ, ∀ i,
        ThresholdMargin (A i) (B i) (fun x => score W (q i) (k i x)) (t i) 1 := by
  constructor
  · rintro ⟨W, h⟩
    obtain ⟨c, _, t, ht⟩ :=
      (shared_direction_iff_rescaled_unit_margin A B q k W hA hB).mp h
    exact ⟨c • W, t, ht⟩
  · rintro ⟨W, t, ht⟩
    refine ⟨W, ?_⟩
    intro i a ha b hb
    linarith [(ht i).1 a ha, (ht i).2 b hb]

noncomputable def exampleKey (i x : Fin 2) : Fin 1 → ℝ :=
  fun _ => if i = 0 then (if x = 0 then 2 else 1) else (if x = 0 then 0 else -1)

noncomputable def exampleScore (i x : Fin 2) : ℝ :=
  score (fun (_ : Fin 1) (_ : Fin 1) => 1) (fun _ => 1) (exampleKey i x)

/-- One scalar weight ranks both inventories, but their strict threshold intervals are disjoint. -/
theorem one_weight_separate_thresholds_needed :
    (∀ i : Fin 2, exampleScore i 1 < exampleScore i 0) ∧
      ¬ ∃ t : ℝ, ∀ i : Fin 2, exampleScore i 1 < t ∧ t < exampleScore i 0 := by
  constructor
  · intro i
    fin_cases i <;> norm_num [exampleScore, score, frobenius, outer, exampleKey, Fin.sum_univ_one]
  · rintro ⟨t, h⟩
    have h1 := (h 0).1
    have h2 := (h 1).2
    norm_num [exampleScore, score, frobenius, outer, exampleKey, Fin.sum_univ_one] at h1 h2
    linarith

end KAM.RetrievalJointThreshold
