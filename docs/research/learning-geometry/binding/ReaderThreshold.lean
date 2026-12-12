import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
A strict pairwise test, with the selected token first in each view.
All entries are full-vocabulary masses. Only the reader advantage must
be positive for the threshold results. Ties never count as wins.
-/
namespace ReaderThreshold
noncomputable section

def mix (a p m : ℝ) := (1-a)*p + a*m

/-- u is the bare deficit. d is the reader advantage. -/
structure View where
  u : ℝ
  d : ℝ
  hd : 0 < d

def wins (x : View) (a : ℝ) := (1-a)*x.u < a*x.d
def cut (x : View) := max 0 x.u / (max 0 x.u + x.d)

theorem mixture_iff (a p f m n : ℝ) (h : n < m) :
    mix a f n < mix a p m ↔ wins ⟨f-p,m-n,sub_pos.mpr h⟩ a := by
  simp only [mix,wins]
  constructor <;> intro h' <;> linarith

theorem aligned_margin {c f : ℝ} (hc : 0 < c) (hf : f ≤ 1) :
    0 < (c+1)/2 - f/2 := by
  linarith

variable (x y z w : View) {a : ℝ}

theorem cut_bounds : 0 ≤ cut x ∧ cut x < 1 := by
  have hn : 0 ≤ max 0 x.u := le_max_left _ _
  have hp := add_pos_of_nonneg_of_pos hn x.hd
  exact ⟨div_nonneg hn hp.le,(div_lt_one hp).mpr (lt_add_of_pos_right _ x.hd)⟩

theorem at_zero : wins x 0 ↔ x.u < 0 := by
  simp [wins]

/-- An adverse or tied decoder ties exactly at the critical share. -/
theorem tie_at_cut (hu : 0 ≤ x.u) : (1-cut x)*x.u = cut x*x.d := by
  have h : cut x * (x.u+x.d) = x.u := by
    unfold cut
    rw [max_eq_right hu]
    exact (eq_div_iff (add_pos_of_nonneg_of_pos hu x.hd).ne').mp rfl
  linarith

theorem single_view (ha : 0 < a) (hb : a ≤ 1) : wins x a ↔ cut x < a := by
  unfold wins cut
  rcases le_total 0 x.u with hu | hu
  · rw [max_eq_right hu, div_lt_iff₀ (add_pos_of_nonneg_of_pos hu x.hd)]
    constructor <;> intro h <;> linarith
  · rw [max_eq_left hu,zero_div]
    exact iff_of_true
      ((mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hb) hu).trans_lt (mul_pos ha x.hd)) ha

/-- Increasing the deficit relative to the reader advantage raises the cut. -/
theorem compare_cuts : cut x ≤ cut y ↔ max 0 x.u * y.d ≤ max 0 y.u * x.d := by
  unfold cut
  rw [div_le_div_iff₀ (add_pos_of_nonneg_of_pos (le_max_left _ _) x.hd)
                       (add_pos_of_nonneg_of_pos (le_max_left _ _) y.hd)]
  constructor <;> intro h <;> linarith

def complete (a : ℝ) := (wins x a ∧ wins y a) ∧ (wins z a ∧ wins w a)
def bottleneck := max (max (cut x) (cut y)) (max (cut z) (cut w))

theorem range : 0 ≤ bottleneck x y z w ∧ bottleneck x y z w < 1 := by
  refine ⟨le_max_of_le_left (le_max_of_le_left (cut_bounds x).1),?_⟩
  simp only [bottleneck,max_lt_iff]
  exact ⟨⟨(cut_bounds x).2,(cut_bounds y).2⟩,⟨(cut_bounds z).2,(cut_bounds w).2⟩⟩

theorem four_views (ha : 0 < a) (hb : a ≤ 1) :
    complete x y z w a ↔ bottleneck x y z w < a := by
  simp only [complete,bottleneck,max_lt_iff,single_view _ ha hb]

/-- The threshold is the greatest lower bound over valid strict wins. -/
theorem exact_infimum :
    IsGLB {a : ℝ | 0 ≤ a ∧ a ≤ 1 ∧ complete x y z w a} (bottleneck x y z w) := by
  obtain ⟨hn,ht⟩ := range x y z w
  constructor
  · rintro a ⟨ha,hb,win⟩
    rcases ha.eq_or_lt with h | h
    · subst a
      simp only [complete,at_zero] at win
      rcases win with ⟨⟨hx,hy⟩,hz,hw⟩
      simp [bottleneck,cut,max_eq_left hx.le,max_eq_left hy.le,max_eq_left hz.le,max_eq_left hw.le]
    · exact ((four_views x y z w h hb).mp win).le
  · intro b lower
    by_contra! greater
    obtain ⟨a,ha,hb⟩ := exists_between (lt_min greater ht)
    obtain ⟨small,below⟩ := lt_min_iff.mp hb
    have pos := hn.trans_lt ha
    exact (not_le_of_gt small) (lower ⟨pos.le,below.le,(four_views x y z w pos below.le).mpr ha⟩)

/-- Attainment is possible exactly when the bare decoder already wins every view. -/
theorem attained_iff :
    complete x y z w (bottleneck x y z w) ↔ complete x y z w 0 := by
  obtain ⟨hn,ht⟩ := range x y z w
  rcases hn.eq_or_lt with h | h
  · rw [← h]
  · constructor
    · intro win
      exact (lt_irrefl _ ((four_views x y z w h ht.le).mp win)).elim
    · intro win
      have le := (exact_infimum x y z w).1 (show (0:ℝ) ∈
        {a : ℝ | 0 ≤ a ∧ a ≤ 1 ∧ complete x y z w a} from ⟨le_rfl,zero_le_one,win⟩)
      exact (not_le_of_gt h le).elim

/-- For a fixed bare law and copy law, only the long one-hot vote changes.
    Each of the two candidate orientations occurs twice in the quartet. -/
def both_tokens (a p f c g : ℝ) :=
  mix a f (g/2) < mix a p ((c+1)/2) ∧ mix a p (c/2) < mix a f ((g+1)/2)

theorem common_preference (a p f c g : ℝ) :
    both_tokens a p f c g ↔ |(1-a)*(p-f)+a*(c-g)/2| < a/2 := by
  rw [abs_lt]
  unfold both_tokens mix
  constructor <;> rintro ⟨h₁,h₂⟩ <;> constructor <;> linarith

theorem balanced_at_thirty (p f c : ℝ) :
    both_tokens (3/10) p f c c ↔ |p-f| < 3/14 := by
  rw [common_preference,abs_lt,abs_lt]
  constructor <;> rintro ⟨h₁,h₂⟩ <;> constructor <;> linarith

#print axioms mixture_iff
#print axioms aligned_margin
#print axioms cut_bounds
#print axioms at_zero
#print axioms tie_at_cut
#print axioms single_view
#print axioms compare_cuts
#print axioms range
#print axioms four_views
#print axioms exact_infimum
#print axioms attained_iff
#print axioms common_preference
#print axioms balanced_at_thirty
end
end ReaderThreshold
