import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Real.Basic
import Mathlib.Logic.Equiv.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

set_option warningAsError true
open scoped BigOperators

/-!
An exact fixed-length theorem for clause relabeling. Bilinearity and invariance
hold on the entire shared feature space. The two candidate views have the same
feature bags. The result does not restrict a nonlinear set scorer.
-/

namespace KAM.PermutationCovariance

variable {I A : Type*} [DecidableEq I]

/-- Map an ordered pair of different slots to any other such pair using two swaps. -/
theorem distinctPair_permutation (i j k l : I) (hij : i ≠ j) (hkl : k ≠ l) :
    ∃ p : Equiv.Perm I, p i = k ∧ p j = l := by
  let p := Equiv.swap i k
  have hi : p i = k := Equiv.swap_apply_left i k
  have hj : k ≠ p j := by
    intro h
    exact hij (p.injective (hi.trans h))
  let q := Equiv.swap (p j) l
  refine ⟨p.trans q, ?_, ?_⟩
  · rw [Equiv.trans_apply, hi]
    exact Equiv.swap_apply_of_ne_of_ne hj hkl
  · exact Equiv.swap_apply_left (p j) l

/-- The coefficient condition applies to entries of any type, including operators. -/
def CoefficientInvariant (C : I → I → A) : Prop :=
  ∀ (p : Equiv.Perm I) i j, C (p i) (p j) = C i j

/-- All diagonal entries agree and all off-diagonal entries agree. -/
theorem coefficient_orbits (C : I → I → A) (h : CoefficientInvariant C)
    (a b : I) (hab : a ≠ b) (i j : I) :
    C i j = if i = j then C a a else C a b := by
  by_cases hij : i = j
  · subst j
    have hs := h (Equiv.swap i a) i i
    rw [Equiv.swap_apply_left] at hs
    simpa using hs.symm
  · obtain ⟨p, hi, hj⟩ := distinctPair_permutation i j a b hij hab
    have hs := h p i j
    rw [hi, hj] at hs
    simpa only [if_neg hij] using hs.symm

/-- Equality of slot indices is the whole invariant coefficient description. -/
theorem invariant_iff_two_values (C : I → I → A) (a b : I) (hab : a ≠ b) :
    CoefficientInvariant C ↔ ∀ i j, C i j = if i = j then C a a else C a b := by
  constructor
  · exact fun h => coefficient_orbits C h a b hab
  · intro h p i j
    simp only [h (p i) (p j), h i j, p.apply_eq_iff_eq]

variable [Fintype I]

noncomputable def score (C : I → I → ℝ) (x y : I → ℝ) : ℝ :=
  ∑ i, ∑ j, C i j * x i * y j

noncomputable def oneHot (i : I) (k : I) : ℝ := if k = i then 1 else 0

/-- Evaluating the score on two one-hot inputs reads out its coefficient. -/
theorem score_oneHot (C : I → I → ℝ) (i j : I) :
    score C (oneHot i) (oneHot j) = C i j := by
  calc
    _ = ∑ k, if k = i then ∑ l, if l = j then C k l else 0 else 0 := by
      unfold score
      apply Finset.sum_congr rfl
      intro k _
      by_cases hk : k = i
      · simp only [if_pos hk]
        apply Finset.sum_congr rfl
        intro l _
        by_cases hl : l = j <;> simp [oneHot, hk, hl]
      · simp [oneHot, hk]
    _ = C i j := by simp

/-- Functional invariance forces entrywise invariance via the two one-hot inputs. -/
theorem score_invariant_implies_coefficients (C : I → I → ℝ)
    (h : ∀ (p : Equiv.Perm I) (x y : I → ℝ),
      score C (fun i => x (p.symm i)) (fun i => y (p.symm i)) = score C x y) :
    CoefficientInvariant C := by
  intro p i j
  have hb (a : I) : (fun k => oneHot a (p.symm k)) = oneHot (p a) := by
    funext k
    simp only [oneHot, p.symm_apply_eq]
  simpa only [hb, score_oneHot] using h p (oneHot i) (oneHot j)

noncomputable def total (x : I → ℝ) : ℝ := ∑ i, x i

noncomputable def paired (x y : I → ℝ) : ℝ := ∑ i, x i * y i

/-- The full score is the two-index all-pairs term plus a diagonal excess. -/
theorem score_normal_form (C : I → I → ℝ) (h : CoefficientInvariant C)
    (a b : I) (hab : a ≠ b) (x y : I → ℝ) :
    score C x y = C a b * total x * total y + (C a a - C a b) * paired x y := by
  calc
    _ = ∑ i, ∑ j, (C a b * (x i * y j) +
        if i = j then (C a a - C a b) * (x i * y i) else 0) := by
      unfold score
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      rw [coefficient_orbits C h a b hab]
      by_cases hij : i = j
      · subst j
        simp only [if_true]
        ring
      · simp only [if_neg hij, add_zero]
        ring
    _ = ∑ i, ((C a b * x i) * total y + (C a a - C a b) * (x i * y i)) := by
      apply Finset.sum_congr rfl
      intro i _
      rw [Finset.sum_add_distrib, Finset.sum_ite_eq]
      simp only [Finset.mem_univ, if_true]
      congr 1
      unfold total
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      ring
    _ = C a b * total x * total y + (C a a - C a b) * paired x y := by
      unfold total paired
      rw [Finset.sum_add_distrib, ← Finset.sum_mul]
      simp only [← Finset.mul_sum]

noncomputable def centered (x y : I → ℝ) : ℝ :=
  paired x y - total x * total y / (Fintype.card I : ℝ)

omit [DecidableEq I] in
/-- The centered statistic is the usual sum of products of deviations. -/
theorem centered_eq_deviation_sum (a : I) (x y : I → ℝ) :
    centered x y = ∑ i, (x i - total x / (Fintype.card I : ℝ)) *
      (y i - total y / (Fintype.card I : ℝ)) := by
  let n : ℝ := Fintype.card I
  have hnNat : 0 < Fintype.card I := Fintype.card_pos_iff.mpr ⟨a⟩
  have hn : n ≠ 0 := by
    have hPos : 0 < n := by
      change 0 < (Fintype.card I : ℝ)
      exact_mod_cast hnNat
    exact ne_of_gt hPos
  let mx := total x / n
  let my := total y / n
  symm
  change (∑ i, (x i - mx) * (y i - my)) = centered x y
  calc
    _ = ∑ i, (x i * y i - x i * my - mx * y i + mx * my) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = paired x y - total x * my - mx * total y + n * (mx * my) := by
      simp only [paired, total, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.sum_mul, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, n, mul_assoc]
    _ = centered x y := by
      change paired x y - total x * (total y / n) - (total x / n) * total y +
        n * (total x / n * (total y / n)) = paired x y - total x * total y / n
      field_simp [hn]
      ring

omit [DecidableEq I] in
/-- Shared bags give equal marginal totals. -/
theorem total_reindex (p : Equiv.Perm I) (x : I → ℝ) :
    total (fun i => x (p i)) = total x := by
  unfold total
  exact Equiv.sum_comp p x

/-- The converse: the coefficient condition is sufficient for functional symmetry. -/
theorem coefficients_imply_score_invariant (C : I → I → ℝ) (h : CoefficientInvariant C)
    (a b : I) (hab : a ≠ b) (p : Equiv.Perm I) (x y : I → ℝ) :
    score C (fun i => x (p.symm i)) (fun i => y (p.symm i)) = score C x y := by
  simp only [score_normal_form C h a b hab, total_reindex, paired]
  rw [Equiv.sum_comp p.symm (fun i => x i * y i)]

/-- Functional symmetry exactly characterizes the two-slot-orbit coefficient family. -/
theorem score_invariant_iff_two_values (C : I → I → ℝ) (a b : I) (hab : a ≠ b) :
    (∀ (p : Equiv.Perm I) (x y : I → ℝ),
      score C (fun i => x (p.symm i)) (fun i => y (p.symm i)) = score C x y) ↔
        ∀ i j, C i j = if i = j then C a a else C a b := by
  rw [← invariant_iff_two_values C a b hab]
  exact ⟨score_invariant_implies_coefficients C, fun h => coefficients_imply_score_invariant C h a b hab⟩

/-- The shared marginal score and all-pairs term cancel between candidate pairings. -/
theorem gap_centered (C : I → I → ℝ) (h : CoefficientInvariant C)
    (a b : I) (hab : a ≠ b) (x y x' y' : I → ℝ)
    (hX : total x = total x') (hY : total y = total y') (bagTerm : ℝ) :
    (bagTerm + score C x y) - (bagTerm + score C x' y') =
      (C a a - C a b) * (centered x y - centered x' y') := by
  simp only [score_normal_form C h a b hab, centered, hX, hY]
  ring

theorem paired_oneHot (a b : I) : paired (oneHot a) (oneHot b) = if a = b then 1 else 0 := by
  calc
    _ = ∑ i, if i = a then oneHot b i else 0 := by
      unfold paired
      apply Finset.sum_congr rfl
      intro i _
      by_cases hi : i = a <;> simp [oneHot, hi]
    _ = _ := by simp [oneHot]

/-- The same-bag one-hot comparison identifies the unique surviving scalar. -/
theorem sharp_gap_witness (C : I → I → ℝ) (a b : I) (hab : a ≠ b) :
    total (oneHot a) = total (oneHot b) ∧
    centered (oneHot a) (oneHot a) - centered (oneHot a) (oneHot b) = 1 ∧
    score C (oneHot a) (oneHot a) - score C (oneHot a) (oneHot b) = C a a - C a b := by
  have hTotal (i : I) : total (oneHot i) = 1 := by simp [total, oneHot]
  refine ⟨by rw [hTotal, hTotal], ?_, by simp only [score_oneHot]⟩
  simp only [centered, paired_oneHot, if_true, if_neg hab, hTotal]
  ring

variable {X Y : Type*} [Fintype X] [Fintype Y]

/-- The vector score sums the scalar clause score over all left/right coordinates. -/
noncomputable def vectorScore (C : I → I → X → Y → ℝ) (x : I → X → ℝ) (y : I → Y → ℝ) : ℝ :=
  ∑ r, ∑ s, score (fun i j => C i j r s) (fun i => x i r) (fun i => y i s)

/-- A common diagonal-minus-off operator contracts the centered pair difference. -/
theorem vector_gap_centered (C : I → I → X → Y → ℝ) (h : CoefficientInvariant C)
    (a b : I) (hab : a ≠ b) (x x' : I → X → ℝ) (y y' : I → Y → ℝ)
    (hX : ∀ r, total (fun i => x i r) = total (fun i => x' i r))
    (hY : ∀ s, total (fun i => y i s) = total (fun i => y' i s)) :
    vectorScore C x y - vectorScore C x' y' = ∑ r, ∑ s, (C a a r s - C a b r s) *
      (centered (fun i => x i r) (fun i => y i s) - centered (fun i => x' i r) (fun i => y' i s)) := by
  unfold vectorScore
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro r _
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro s _
  have hc : CoefficientInvariant (fun i j => C i j r s) := fun p i j => congrFun (congrFun (h p i j) r) s
  simpa only [zero_add] using gap_centered _ hc a b hab _ _ _ _ (hX r) (hY s) 0

#print axioms distinctPair_permutation
#print axioms coefficient_orbits
#print axioms invariant_iff_two_values
#print axioms score_oneHot
#print axioms score_invariant_implies_coefficients
#print axioms score_normal_form
#print axioms centered_eq_deviation_sum
#print axioms total_reindex
#print axioms coefficients_imply_score_invariant
#print axioms score_invariant_iff_two_values
#print axioms gap_centered
#print axioms paired_oneHot
#print axioms sharp_gap_witness
#print axioms vector_gap_centered

end KAM.PermutationCovariance
