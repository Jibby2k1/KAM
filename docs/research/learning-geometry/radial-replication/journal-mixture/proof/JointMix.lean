import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Calibrated target probabilities and fixed, equal arithmetic mixtures. -/
namespace JointMix
noncomputable section
open Real

def loss (p : ℝ) := -log p
def mixed (p c : ℝ) := loss ((p+c)/2)
def gap (p c : ℝ) := log (cosh (log (p/c)/2))
def advantage (s b : ℝ) := loss b - loss s
def afterMix (s b c : ℝ) := mixed b c - mixed s c

variable {p c s b : ℝ}

theorem factor (hp : 0 < p) (hc : 0 < c) :
    (p+c)/2 = exp ((log p + log c)/2) * cosh (log (p/c)/2) := by
  rw [log_div hp.ne' hc.ne', cosh_eq, ← mul_div_assoc, mul_add, ← exp_add, ← exp_add]
  rw [show (log p + log c)/2 + (log p - log c)/2 = log p by ring,
      show (log p + log c)/2 + -((log p - log c)/2) = log c by ring,
      exp_log hp, exp_log hc]

theorem decomposition (hp : 0 < p) (hc : 0 < c) :
    mixed p c = (loss p + loss c) / 2 - gap p c := by
  unfold mixed loss gap
  rw [factor hp hc, log_mul (exp_pos _).ne' (cosh_pos _).ne', log_exp]
  ring

theorem paired (hs : 0 < s) (hb : 0 < b) (hc : 0 < c) :
    afterMix s b c = advantage s b / 2 + (gap s c - gap b c) := by
  rw [afterMix, decomposition hb hc, decomposition hs hc, advantage]
  ring

theorem gap_symmetric (hp : 0 < p) (hc : 0 < c) : gap p c = gap c p := by
  rw [gap, gap, log_div hp.ne' hc.ne', log_div hc.ne' hp.ne',
    show (log p - log c)/2 = -((log c - log p)/2) by ring, cosh_neg]

theorem gap_nonneg (hp : 0 < p) (hc : 0 < c) : 0 ≤ gap p c := by
  have hh : 0 < (p+c)/2 := by linarith
  have h : p*c ≤ (p+c)/2*((p+c)/2) := by nlinarith [sq_nonneg (p-c)]
  have bound := log_le_log (mul_pos hp hc) h
  rw [log_mul hp.ne' hc.ne', log_mul hh.ne' hh.ne'] at bound
  have e := decomposition hp hc
  unfold mixed loss at e
  linarith

theorem gap_pos (hp : 0 < p) (hc : 0 < c) (hne : p ≠ c) : 0 < gap p c := by
  have hh : 0 < (p+c)/2 := by linarith
  have h : p*c < (p+c)/2*((p+c)/2) := by nlinarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hne)]
  have bound := log_lt_log (mul_pos hp hc) h
  rw [log_mul hp.ne' hc.ne', log_mul hh.ne' hh.ne'] at bound
  have e := decomposition hp hc
  unfold mixed loss at e
  linarith

theorem gap_zero (hp : 0 < p) (hc : 0 < c) : gap p c = 0 ↔ p = c := by
  constructor
  · intro h
    by_contra hn
    exact (gap_pos hp hc hn).ne' h
  · rintro rfl
    have h := decomposition hp hp
    rw [mixed, add_self_div_two, add_self_div_two] at h
    linarith

theorem gap_order (hs : 0 < s) (hb : 0 < b) (hc : 0 < c) :
    gap b c < gap s c ↔ 0 < (s-b)*(s*b-c^2) := by
  have es := decomposition hs hc
  have eb := decomposition hb hc
  unfold mixed loss at es eb
  have h1 : 0 < (s+c)/2 := by linarith
  have h2 : 0 < (b+c)/2 := by linarith
  have cmp := log_lt_log_iff (mul_pos hs (mul_pos h2 h2)) (mul_pos hb (mul_pos h1 h1))
  rw [log_mul hs.ne' (mul_pos h2 h2).ne', log_mul hb.ne' (mul_pos h1 h1).ne',
      log_mul h1.ne' h1.ne', log_mul h2.ne' h2.ne'] at cmp
  constructor
  · intro h
    have x := cmp.mp (by linarith)
    nlinarith only [x]
  · intro h
    have x := cmp.mpr (by nlinarith only [h])
    linarith

theorem above_half (hs : 0 < s) (hb : 0 < b) (hc : 0 < c) :
    advantage s b / 2 < afterMix s b c ↔ 0 < (s-b)*(s*b-c^2) := by
  rw [paired hs hb hc, ← gap_order hs hb hc]
  constructor <;> intro h <;> linarith

theorem half_cutoff (hs : 0 < s) (hb : 0 < b) (hc : 0 < c) (hne : s ≠ b) :
    (|advantage s b| / 2 < |afterMix s b c| ↔ c^2 < s*b) ∧
    (|afterMix s b c| < |advantage s b| / 2 ↔ s*b < c^2) ∧
    (|afterMix s b c| = |advantage s b| / 2 ↔ s*b = c^2) := by
  have ordered {x y : ℝ} (hy : 0 < y) (h : y < x) :
      (|advantage x y| / 2 < |afterMix x y c| ↔ c^2 < x*y) ∧
      (|afterMix x y c| < |advantage x y| / 2 ↔ x*y < c^2) := by
    have hx := hy.trans h
    have ha : 0 < advantage x y := by
      unfold advantage loss
      linarith [log_lt_log hy h]
    have hm : 0 < afterMix x y c := by
      unfold afterMix mixed loss
      have t := log_lt_log (show 0 < (y+c)/2 by linarith)
        (show (y+c)/2 < (x+c)/2 by linarith)
      linarith
    rw [abs_of_pos ha, abs_of_pos hm]
    constructor
    · rw [above_half hx hy hc]
      exact ⟨fun e => by_contra fun he =>
          (not_lt.mpr (mul_nonpos_of_nonneg_of_nonpos (sub_pos.mpr h).le
            (sub_nonpos.mpr (not_lt.mp he)))) e,
        fun e => mul_pos (sub_pos.mpr h) (sub_pos.mpr e)⟩
    · have swap := above_half hy hx hc
      rw [show advantage y x = -advantage x y by unfold advantage; ring,
        show afterMix y x c = -afterMix x y c by unfold afterMix; ring,
        show (y-x)*(y*x-c^2) = (x-y)*(c^2-x*y) by ring] at swap
      constructor
      · intro e
        have u := swap.mp (by linarith)
        by_contra he
        exact (not_lt.mpr (mul_nonpos_of_nonneg_of_nonpos (sub_pos.mpr h).le
          (sub_nonpos.mpr (not_lt.mp he)))) u
      · intro e
        have u := swap.mpr (mul_pos (sub_pos.mpr h) (sub_pos.mpr e))
        linarith
  have both : (|advantage s b| / 2 < |afterMix s b c| ↔ c^2 < s*b) ∧
      (|afterMix s b c| < |advantage s b| / 2 ↔ s*b < c^2) := by
    rcases lt_or_gt_of_ne hne with h | h
    · rw [show advantage s b = -advantage b s by unfold advantage; ring,
          show afterMix s b c = -afterMix b s c by unfold afterMix; ring,
          abs_neg, abs_neg, mul_comm s b]
      exact ordered hs h
    · exact ordered hb h
  refine ⟨both.1, both.2, ?_⟩
  rw [eq_iff_le_not_lt, eq_iff_le_not_lt (a := s*b), ← not_lt, ← not_lt (a := c^2),
      both.1, both.2]

section Aggregate
variable {I : Type*} [Fintype I]

def mean (x : I → ℝ) := (∑ i, x i) / Fintype.card I

theorem mixture_mean (P C : I → ℝ) (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 < C i) :
    mean (fun i => mixed (P i) (C i)) =
      (mean (fun i => loss (P i)) + mean (fun i => loss (C i))) / 2 -
      mean (fun i => gap (P i) (C i)) := by
  simp only [mean, decomposition (hp _) (hc _), Finset.sum_sub_distrib,
    div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib]
  ring

theorem paired_mean (S B C : I → ℝ) (hs : ∀ i, 0 < S i) (hb : ∀ i, 0 < B i)
    (hc : ∀ i, 0 < C i) :
    mean (fun i => afterMix (S i) (B i) (C i)) =
      mean (fun i => advantage (S i) (B i)) / 2 +
      (mean (fun i => gap (S i) (C i)) - mean (fun i => gap (B i) (C i))) := by
  simp only [mean, paired (hs _) (hb _) (hc _), Finset.sum_add_distrib,
    Finset.sum_sub_distrib, div_eq_mul_inv, ← Finset.sum_mul]
  ring

end Aggregate

end
end JointMix
#print axioms JointMix.factor
#print axioms JointMix.decomposition
#print axioms JointMix.paired
#print axioms JointMix.gap_symmetric
#print axioms JointMix.gap_nonneg
#print axioms JointMix.gap_pos
#print axioms JointMix.gap_zero
#print axioms JointMix.gap_order
#print axioms JointMix.above_half
#print axioms JointMix.half_cutoff
#print axioms JointMix.mixture_mean
#print axioms JointMix.paired_mean
