import Offset

noncomputable section
namespace Frozen
open Finset

variable {C V : Type} [Fintype C] [Fintype V]
variable (w : C → ℝ) (z a : C → V → ℝ) (b : V → ℝ) (t : ℝ)

def alignment := ∑ u, ∑ v, ∑ x, w x * center w z x u v * center w a x u v

def scale := alignment w z a / scatter w a

def defect := scatter w z - alignment w z a ^ 2 / scatter w a

omit [Fintype V] in
theorem avg_diff (v : V) :
    avg w (diff z a t) v = avg w z v - t * avg w a v := by
  simp only [avg, diff, mul_sum, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  ring

omit [Fintype V] in
theorem centered_diff (x : C) (u v : V) :
    center w (diff z a t) x u v = center w z x u v - t * center w a x u v := by
  simp only [center, avg_diff, gap, diff]
  ring

theorem quadratic :
    scatter w (diff z a t) =
    scatter w z - 2 * t * alignment w z a + t ^ 2 * scatter w a := by
  simp only [scatter, alignment, centered_diff, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intro u _
  apply sum_congr rfl
  intro v _
  apply sum_congr rfl
  intro x _
  ring

theorem scatter_nonneg (hw : ∀ x, 0 ≤ w x) : 0 ≤ scatter w z :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ =>
    sum_nonneg fun x _ => mul_nonneg (hw x) (sq_nonneg _)

theorem at_scale (ha : 0 < scatter w a) :
    scatter w (diff z a t) = defect w z a + scatter w a * (t - scale w z a) ^ 2 := by
  rw [quadratic, defect, scale]
  have hn := ha.ne'
  field_simp
  ring

theorem attained (ha : 0 < scatter w a) (hs : ∑ x, w x = 1) :
    score w (diff z a (scale w z a)) (avg w (diff z a (scale w z a))) = defect w z a := by
  rw [bias_attained _ _ hs, at_scale _ _ _ _ ha]
  ring

theorem defect_nonneg (hw : ∀ x, 0 ≤ w x) (ha : 0 < scatter w a) :
    0 ≤ defect w z a := by
  have h := scatter_nonneg w (diff z a (scale w z a)) hw
  rw [at_scale _ _ _ _ ha, sub_self] at h
  simpa using h

theorem full_split (ha : 0 < scatter w a) (hs : ∑ x, w x = 1) :
    score w (diff z a t) b =
    defect w z a + scatter w a * (t - scale w z a) ^ 2 + offset w (diff z a t) b := by
  rw [bias_split _ _ _ hs, at_scale _ _ _ _ ha]

theorem lower_bound (ha : 0 < scatter w a) (hs : ∑ x, w x = 1) :
    defect w z a ≤ score w (diff z a t) b := by
  rw [full_split _ _ _ _ _ ha hs]
  exact (le_add_of_nonneg_right (mul_nonneg ha.le (sq_nonneg _))).trans
    (le_add_of_nonneg_right (offset_nonneg _ _ _))

theorem equality (ha : 0 < scatter w a) (hs : ∑ x, w x = 1) :
    score w (diff z a t) b = defect w z a ↔
    t = scale w z a ∧
      ∀ u v, avg w (diff z a t) u - avg w (diff z a t) v = b u - b v := by
  rw [full_split _ _ _ _ _ ha hs, add_assoc, add_eq_left,
    add_eq_zero_iff_of_nonneg (mul_nonneg ha.le (sq_nonneg _)) (offset_nonneg _ _ _),
    mul_eq_zero, or_iff_right ha.ne', sq_eq_zero_iff, sub_eq_zero, offset_zero]

theorem unaligned (ha : 0 < scatter w a) (hs : ∑ x, w x = 1)
    (hn : alignment w z a ≤ 0) (ht : 0 < t) :
    scatter w z < score w (diff z a t) b := by
  apply lt_of_lt_of_le _ (bias_lower _ _ _ hs)
  rw [quadratic]
  have h : 2 * t * alignment w z a ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (by positivity) hn
  linarith [mul_pos (sq_pos_of_pos ht) ha]

theorem flat (hw : ∀ x, 0 ≤ w x) (ha : scatter w a = 0) :
    alignment w z a = 0 ∧ scatter w (diff z a t) = scatter w z := by
  have h : alignment w z a = 0 := by
    by_contra hn
    have hq := scatter_nonneg w
      (diff z a ((scatter w z + 1) / (2 * alignment w z a))) hw
    rw [quadratic, ha, mul_zero, add_zero] at hq
    have he : 2 * ((scatter w z + 1) / (2 * alignment w z a)) *
        alignment w z a = scatter w z + 1 := by field_simp
    linarith
  exact ⟨h, by rw [quadratic, ha, h]; ring⟩

variable [Nonempty V]
theorem positive_recovery (hw : ∀ x, 0 < w x) (ha : 0 < scatter w a)
    (hs : ∑ x, w x = 1) :
    (∃ k : ℝ, 0 < k ∧ ∃ d : V → ℝ, ∀ x, prob (z x) = prob (edit a k d x)) ↔
    0 < scale w z a ∧ defect w z a = 0 := by
  constructor
  · rintro ⟨k,hk,d,hd⟩
    have he := (exact_recovery _ _ _ _ _ hw).mpr hd
    have hz : defect w z a = 0 :=
      le_antisymm ((lower_bound _ _ _ _ _ ha hs).trans_eq he)
        (defect_nonneg _ _ _ (fun x => (hw x).le) ha)
    have hk' := ((equality _ _ _ d k ha hs).mp (he.trans hz.symm)).1
    exact ⟨hk' ▸ hk, hz⟩
  rintro ⟨hp,hz⟩
  exact ⟨scale w z a, hp, avg w (diff z a (scale w z a)),
    (exact_recovery _ _ _ _ _ hw).mp ((attained _ _ _ ha hs).trans hz)⟩

#print axioms avg_diff
#print axioms centered_diff
#print axioms quadratic
#print axioms scatter_nonneg
#print axioms at_scale
#print axioms attained
#print axioms defect_nonneg
#print axioms full_split
#print axioms lower_bound
#print axioms equality
#print axioms unaligned
#print axioms flat
#print axioms positive_recovery

end Frozen
