import Odds

noncomputable section
namespace Frozen
open Finset

variable {C V : Type} [Fintype C] [Fintype V]
variable (w : C → ℝ) (z a : C → V → ℝ) (b : V → ℝ)

def avg (v : V) := ∑ x, w x * z x v

def center (x : C) (u v : V) := gap z x u v - (avg w z u - avg w z v)

def score := ∑ u, ∑ v, ∑ x, w x * (gap z x u v - (b u - b v)) ^ 2

def scatter := ∑ u, ∑ v, ∑ x, w x * center w z x u v ^ 2

def offset := ∑ u, ∑ v, ((avg w z u - avg w z v) - (b u - b v)) ^ 2

omit [Fintype V] in
theorem avg_gap (u v : V) : ∑ x, w x * gap z x u v = avg w z u - avg w z v := by
  simp only [gap, avg, mul_sub, sum_sub_distrib]

omit [Fintype V] in
theorem centered (hw : ∑ x, w x = 1) (u v : V) :
    ∑ x, w x * center w z x u v = 0 := by
  simp only [center, mul_sub, sum_sub_distrib, ← sum_mul, hw, one_mul, avg_gap, avg,
    sub_self]

omit [Fintype V] in
theorem split_gap (hw : ∑ x, w x = 1) (u v : V) :
    ∑ x, w x * (gap z x u v - (b u - b v)) ^ 2 =
      (∑ x, w x * center w z x u v ^ 2) +
      ((avg w z u - avg w z v) - (b u - b v)) ^ 2 := by
  let d := (avg w z u - avg w z v) - (b u - b v)
  have h (x : C) : w x * (gap z x u v - (b u - b v)) ^ 2 =
      w x * center w z x u v ^ 2 + (w x * center w z x u v) * (2 * d) +
      w x * d ^ 2 := by
    unfold center d
    ring
  simp only [h, sum_add_distrib, ← sum_mul, hw, centered w z hw, zero_mul, add_zero,
    one_mul, d]

theorem bias_split (hw : ∑ x, w x = 1) :
    score w z b = scatter w z + offset w z b := by
  simp only [score, scatter, offset, split_gap w z b hw, sum_add_distrib]

theorem offset_nonneg : 0 ≤ offset w z b :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _

theorem offset_zero :
    offset w z b = 0 ↔ ∀ u v, avg w z u - avg w z v = b u - b v := by
  simp only [offset, sum_eq_zero_iff_of_nonneg (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _),
    sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _), mem_univ, forall_true_left,
    sq_eq_zero_iff, sub_eq_zero]

theorem bias_attained (hw : ∑ x, w x = 1) :
    score w z (avg w z) = scatter w z := by
  rw [bias_split w z _ hw, (offset_zero w z _).mpr (fun _ _ => rfl), add_zero]

theorem bias_lower (hw : ∑ x, w x = 1) :
    scatter w z ≤ score w z b := by
  rw [bias_split w z b hw]
  exact le_add_of_nonneg_right (offset_nonneg w z b)

theorem score_nonneg (hw : ∀ x, 0 ≤ w x) : 0 ≤ score w z b :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ =>
    sum_nonneg fun x _ => mul_nonneg (hw x) (sq_nonneg _)

theorem score_zero (hw : ∀ x, 0 < w x) :
    score w z b = 0 ↔ ∀ x u v, gap z x u v = b u - b v := by
  unfold score
  rw [sum_eq_zero_iff_of_nonneg (fun _ _ => sum_nonneg fun _ _ =>
    sum_nonneg fun x _ => mul_nonneg (hw x).le (sq_nonneg _))]
  simp only [sum_eq_zero_iff_of_nonneg (fun _ _ =>
    sum_nonneg fun x _ => mul_nonneg (hw x).le (sq_nonneg _)),
    sum_eq_zero_iff_of_nonneg (fun x _ => mul_nonneg (hw x).le (sq_nonneg _)),
    mem_univ, forall_true_left, mul_eq_zero, (hw _).ne', false_or, sq_eq_zero_iff, sub_eq_zero]
  exact ⟨fun h x u v => h u v x, fun h u v x => h x u v⟩

variable [Nonempty V] (t : ℝ)

theorem exact_recovery (hw : ∀ x, 0 < w x) :
    score w (diff z a t) b = 0 ↔ ∀ x, prob (z x) = prob (edit a t b x) := by
  rw [score_zero _ _ _ hw, repair_iff]

theorem exists_recovery (hw : ∀ x, 0 < w x) (hs : ∑ x, w x = 1) :
    scatter w (diff z a t) = 0 ↔
    ∃ d : V → ℝ, ∀ x, prob (z x) = prob (edit a t d x) := by
  constructor
  · intro h
    exact ⟨avg w (diff z a t), (exact_recovery _ _ _ _ _ hw).mp
      ((bias_attained _ _ hs).trans h)⟩
  rintro ⟨d,hd⟩
  apply le_antisymm
  · exact (bias_lower _ _ d hs).trans_eq ((exact_recovery _ _ _ _ _ hw).mpr hd)
  rw [← bias_attained _ _ hs]
  exact score_nonneg _ _ _ fun x => (hw x).le

#print axioms avg_gap
#print axioms centered
#print axioms split_gap
#print axioms bias_split
#print axioms offset_nonneg
#print axioms offset_zero
#print axioms bias_attained
#print axioms bias_lower
#print axioms score_nonneg
#print axioms score_zero
#print axioms exact_recovery
#print axioms exists_recovery

end Frozen
