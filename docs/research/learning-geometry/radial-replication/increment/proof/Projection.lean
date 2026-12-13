import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

noncomputable section
namespace FisherSegment
open Finset

variable {I : Type*} [Fintype I]

def unit (t : ℝ) : Prop := 0 ≤ t ∧ t ≤ 1

def point (c d : I → ℝ) (t : ℝ) (i : I) := c i + t * (d i - c i)

def dist2 (b p q : I → ℝ) := ∑ i, (p i - q i)^2 / b i

def dot (b p q c d : I → ℝ) := ∑ i, (p i - q i) * (d i - c i) / b i

def coeff (b p c d : I → ℝ) :=
  max 0 (min 1 (dot b p c c d / dist2 b d c))

def project (b p c d : I → ℝ) := point c d (coeff b p c d)

theorem coeff_unit (b p c d : I → ℝ) : unit (coeff b p c d) := by
  exact ⟨le_max_left _ _, max_le zero_le_one (min_le_left _ _)⟩

omit [Fintype I] in
theorem point_positive {c d : I → ℝ} {t : ℝ} (ht : unit t)
    (hc : ∀ i, 0 < c i) (hd : ∀ i, 0 < d i) (i : I) : 0 < point c d t i := by
  unfold point
  rcases lt_or_eq_of_le ht.1 with h | h
  · nlinarith [mul_pos h (hd i), mul_nonneg (sub_nonneg.mpr ht.2) (hc i).le]
  · rw [← h, zero_mul, add_zero]
    exact hc i

theorem point_sum {c d : I → ℝ} (t : ℝ) (hc : ∑ i, c i = 1) (hd : ∑ i, d i = 1) :
    ∑ i, point c d t i = 1 := by
  unfold point
  rw [sum_add_distrib, ← mul_sum, sum_sub_distrib, hc, hd]
  ring

theorem dist_pos {b d c : I → ℝ} (hb : ∀ i, 0 < b i) (hne : d ≠ c) :
    0 < dist2 b d c := by
  obtain ⟨i, hi⟩ : ∃ i, d i ≠ c i := by
    by_contra bad
    exact hne (funext fun j => by
      by_contra h
      exact bad ⟨j,h⟩)
  exact sum_pos' (fun j _ => div_nonneg (sq_nonneg _) (hb j).le)
    ⟨i, mem_univ i, div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hi)) (hb i)⟩

theorem identical (b p c : I → ℝ) : coeff b p c c = 0 ∧ project b p c c = c := by
  constructor
  · simp [coeff, dist2]
  · funext i
    simp [project, point]

theorem residual (b p c d : I → ℝ) (t : ℝ) :
    dot b p (point c d t) c d = dot b p c c d - t * dist2 b d c := by
  unfold dot dist2 point
  rw [mul_sum, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  ring

theorem zero_bound {a z : ℝ} (hz : 0 < z) (h : max 0 (min 1 (a/z)) = 0) :
    a ≤ 0 := by
  have w : min 1 (a/z) ≤ 0 := h ▸ le_max_right 0 (min 1 (a/z))
  rcases le_total 1 (a/z) with hh | hh
  · rw [min_eq_left hh] at w
    linarith
  · rw [min_eq_right hh] at w
    simpa using (div_le_iff₀ hz).mp w

theorem one_bound {a z : ℝ} (hz : 0 < z) (h : max 0 (min 1 (a/z)) = 1) :
    z ≤ a := by
  have w : 1 ≤ a/z := by
    rcases le_total 0 (min 1 (a/z)) with hh | hh
    · rw [max_eq_right hh] at h
      exact h ▸ min_le_right 1 (a/z)
    · rw [max_eq_left hh] at h
      linarith
  simpa using (le_div_iff₀ hz).mp w

theorem inside_bound {a z : ℝ} (hz : 0 < z) (h : 0 < max 0 (min 1 (a/z)))
    (g : max 0 (min 1 (a/z)) < 1) : a - max 0 (min 1 (a/z)) * z = 0 := by
  rcases le_total 0 (min 1 (a/z)) with hh | hh
  · rw [max_eq_right hh] at g ⊢
    rcases le_total 1 (a/z) with he | he
    · rw [min_eq_left he] at g
      linarith
    · rw [min_eq_right he, div_mul_cancel₀ _ hz.ne', sub_self]
  · rw [max_eq_left hh] at h
    linarith

variable {b p c d : I → ℝ}

theorem boundaries (hb : ∀ i, 0 < b i) :
    (coeff b p c d = 0 → dot b p (project b p c d) c d ≤ 0) ∧
    (coeff b p c d = 1 → 0 ≤ dot b p (project b p c d) c d) ∧
    (0 < coeff b p c d → coeff b p c d < 1 → dot b p (project b p c d) c d = 0) := by
  by_cases h : d = c
  · subst d
    simp [dot]
  have hz := dist_pos hb h
  unfold project
  rw [residual]
  refine ⟨fun h0 => ?_, fun h1 => ?_, fun hl hu => inside_bound hz hl hu⟩
  · rw [h0, zero_mul, sub_zero]
    exact zero_bound hz h0
  · rw [h1, one_mul]
    exact sub_nonneg.mpr (one_bound hz h1)

theorem normal (hb : ∀ i, 0 < b i) {s : ℝ} (hs : unit s) :
    (s - coeff b p c d) * dot b p (project b p c d) c d ≤ 0 := by
  have ht := coeff_unit b p c d
  obtain ⟨h0,h1,hmid⟩ := boundaries (p := p) (c := c) (d := d) hb
  rcases lt_or_eq_of_le ht.1 with hl | hl
  · rcases lt_or_eq_of_le ht.2 with hu | hu
    · rw [hmid hl hu, mul_zero]
    · exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (hu.symm ▸ hs.2)) (h1 hu)
  · exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr (hl ▸ hs.1)) (h0 hl.symm)

theorem distance_line (b c d : I → ℝ) (s t : ℝ) :
    dist2 b (point c d t) (point c d s) = (s - t)^2 * dist2 b d c := by
  unfold dist2 point
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  ring

theorem expansion (b p c d : I → ℝ) (s t : ℝ) :
    dist2 b p (point c d s) =
    dist2 b p (point c d t) + dist2 b (point c d t) (point c d s) -
    2 * ((s - t) * dot b p (point c d t) c d) := by
  unfold dist2 dot point
  rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  ring

theorem pythagorean (hb : ∀ i, 0 < b i) {s : ℝ} (hs : unit s) :
    dist2 b p (project b p c d) + dist2 b (project b p c d) (point c d s)
    ≤ dist2 b p (point c d s) := by
  rw [expansion b p c d s (coeff b p c d)]
  have h := normal (p := p) (c := c) (d := d) hb hs
  unfold project at *
  linarith

theorem interior_equality (hb : ∀ i, 0 < b i)
    (hl : 0 < coeff b p c d) (hu : coeff b p c d < 1) (s : ℝ) :
    dist2 b p (point c d s) =
    dist2 b p (project b p c d) + dist2 b (project b p c d) (point c d s) := by
  have h := (boundaries hb).2.2 hl hu
  unfold project at *
  rw [expansion b p c d s (coeff b p c d), h, mul_zero, mul_zero, sub_zero]

theorem best (hb : ∀ i, 0 < b i) {s : ℝ} (hs : unit s) :
    dist2 b p (project b p c d) ≤ dist2 b p (point c d s) := by
  apply le_trans _ (pythagorean hb hs)
  exact le_add_of_nonneg_right (sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hb i).le)

theorem unique_coeff (hb : ∀ i, 0 < b i) (hne : d ≠ c)
    {s : ℝ} (hs : unit s) (h : s ≠ coeff b p c d) :
    dist2 b p (project b p c d) < dist2 b p (point c d s) := by
  apply lt_of_lt_of_le _ (pythagorean hb hs)
  apply lt_add_of_pos_right
  unfold project
  rw [distance_line]
  exact mul_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr h)) (dist_pos hb hne)

theorem unique_point (hb : ∀ i, 0 < b i) {s : ℝ} (hs : unit s)
    (h : dist2 b p (point c d s) ≤ dist2 b p (project b p c d)) :
    point c d s = project b p c d := by
  by_contra bad
  have hpos := dist_pos hb (Ne.symm bad)
  have hbound := pythagorean (p := p) (c := c) (d := d) hb hs
  linarith

theorem fixes_segment (hb : ∀ i, 0 < b i) {s : ℝ} (hs : unit s) :
    project b (point c d s) c d = point c d s := by
  symm
  apply unique_point hb hs
  have hz : dist2 b (point c d s) (point c d s) = 0 := by simp [dist2]
  rw [hz]
  exact sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hb i).le

theorem idempotent (hb : ∀ i, 0 < b i) :
    project b (project b p c d) c d = project b p c d :=
  fixes_segment hb (coeff_unit b p c d)

theorem projected_probability (b p : I → ℝ) (hc : ∀ i, 0 < c i) (hd : ∀ i, 0 < d i)
    (nc : ∑ i, c i = 1) (nd : ∑ i, d i = 1) :
    (∀ i, 0 < project b p c d i) ∧ ∑ i, project b p c d i = 1 :=
  ⟨point_positive (coeff_unit b p c d) hc hd, point_sum _ nc nd⟩

theorem restore (b p c d : I → ℝ) :
    project b p c d + (p - project b p c d) = p := by
  exact add_sub_cancel _ _

theorem log_saving (hb : ∀ i, 0 < b i) (hp : ∀ i, 0 < p i)
    (hc : ∀ i, 0 < c i) (hd : ∀ i, 0 < d i) (y : I) :
    Real.log (p y / b y) - Real.log (project b p c d y / b y) =
    Real.log (p y / project b p c d y) := by
  have hq : 0 < project b p c d y := point_positive (coeff_unit b p c d) hc hd y
  rw [Real.log_div (hp y).ne' (hb y).ne', Real.log_div hq.ne' (hb y).ne',
      Real.log_div (hp y).ne' hq.ne']
  ring

#print axioms coeff_unit
#print axioms point_positive
#print axioms point_sum
#print axioms dist_pos
#print axioms identical
#print axioms residual
#print axioms zero_bound
#print axioms one_bound
#print axioms inside_bound
#print axioms boundaries
#print axioms normal
#print axioms distance_line
#print axioms expansion
#print axioms pythagorean
#print axioms interior_equality
#print axioms best
#print axioms unique_coeff
#print axioms unique_point
#print axioms fixes_segment
#print axioms idempotent
#print axioms projected_probability
#print axioms restore
#print axioms log_saving
end FisherSegment
