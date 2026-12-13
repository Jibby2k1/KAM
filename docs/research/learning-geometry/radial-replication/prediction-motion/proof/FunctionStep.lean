import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open Finset Real
namespace FunctionStep
noncomputable section

theorem trapezoid (t : ℝ) (ht : 0 ≤ t) : 2 * (exp t - 1) ≤ t * (exp t + 1) := by
  have f (x : ℝ) : HasDerivAt (fun z => 2 * (exp z - 1)) (2 * exp x) x :=
    ((hasDerivAt_exp x).sub_const 1).const_mul 2
  have g (x : ℝ) : HasDerivAt (fun z => z * (exp z + 1)) (1*(exp x+1)+x*exp x) x :=
    (hasDerivAt_id' x).mul ((hasDerivAt_exp x).add_const 1)
  refine image_le_of_deriv_right_le_deriv_boundary
    (f := fun z => 2*(exp z-1)) (f' := fun x => 2*exp x)
    (B := fun z => z*(exp z+1)) (B' := fun x => 1*(exp x+1)+x*exp x)
    (a := 0) (b := t) (fun x _ => (f x).continuousAt.continuousWithinAt)
    (fun x _ => (f x).hasDerivWithinAt) (by simp)
    (fun x _ => (g x).continuousAt.continuousWithinAt)
    (fun x _ => (g x).hasDerivWithinAt) ?_ (Set.right_mem_Icc.mpr ht)
  intro x _
  have h := mul_le_mul_of_nonneg_right (add_one_le_exp (-x)) (exp_pos x).le
  rw [← exp_add, neg_add_cancel, exp_zero] at h
  linarith

def lm (a b : ℝ) := if b = a then a else (b-a)/(log b-log a)

theorem lm_comm (a b : ℝ) : lm a b = lm b a := by
  by_cases h : a = b
  · rw [h]
  · simp only [lm, if_neg h, if_neg (Ne.symm h)]
    rw [← neg_sub a b, ← neg_sub (log a) (log b), neg_div_neg_eq]

theorem lm_lt_case {a b : ℝ} (ha : 0 < a) (h : a < b) :
    a ≤ lm a b ∧ lm a b ≤ (a+b)/2 := by
  have hb := ha.trans h
  have ht := sub_pos.mpr (log_lt_log ha h)
  have e : exp (log b - log a) = b/a := by rw [exp_sub, exp_log hb, exp_log ha]
  have l := add_one_le_exp (log b-log a)
  have u := trapezoid (log b-log a) ht.le
  rw [e] at l u
  rw [lm,if_neg h.ne']
  constructor
  · rw [le_div_iff₀ ht]
    rw [le_div_iff₀ ha] at l
    linarith
  · rw [div_le_iff₀ ht]
    have z := mul_le_mul_of_nonneg_right u ha.le
    field_simp at z
    linarith

theorem lm_bounds {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    min a b ≤ lm a b ∧ lm a b ≤ (a+b)/2 := by
  rcases lt_trichotomy a b with h|h|h
  · rw [min_eq_left h.le]
    exact lm_lt_case ha h
  · subst b
    simp only [lm, if_true, min_self]
    constructor <;> linarith
  · rw [min_eq_right h.le, lm_comm, add_comm]
    exact lm_lt_case hb h

theorem lm_secant {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    lm a b * (log b-log a) = b-a := by
  by_cases h : b = a
  · subst b
    simp
  · rw [lm, if_neg h, div_mul_cancel₀]
    exact sub_ne_zero.mpr (fun e => h (log_injOn_pos hb ha e))

variable {I : Type} [Fintype I] [Nonempty I]

def Z (u : I → ℝ) := ∑ i, exp (u i)
def prob (u : I → ℝ) (i : I) := exp (u i) / Z u
def mean (w d : I → ℝ) := ∑ i, w i*d i
def energy (w d : I → ℝ) (b : ℝ) := ∑ i, w i * (d i-b)^2
def center (d : I → ℝ) := (∑ i, d i) / Fintype.card I
def centerSq (d : I → ℝ) := ∑ i, (d i-center d)^2
def fisher (u d : I → ℝ) := energy (prob u) d (mean (prob u) d) / 2
def kl (u v : I → ℝ) := ∑ i, prob u i * (log (prob u i) - log (prob v i))
def sym (u v : I → ℝ) := (kl u v + kl v u)/2
def jump (u v : I → ℝ) (i : I) := v i-u i
def shift (u v : I → ℝ) := log (Z v)-log (Z u)
def wt (u v : I → ℝ) (i : I) := lm (prob u i) (prob v i)

theorem zpos (u : I → ℝ) : 0 < Z u :=
  sum_pos (fun i _ => exp_pos (u i)) univ_nonempty

theorem ppos (u : I → ℝ) (i : I) : 0 < prob u i := div_pos (exp_pos _) (zpos u)

theorem unit (u : I → ℝ) : ∑ i, prob u i = 1 := by
  simp only [prob, div_eq_mul_inv, ← sum_mul]
  rw [← div_eq_mul_inv]
  exact div_self (zpos u).ne'

theorem logchange (u v : I → ℝ) (i : I) :
    log (prob v i) - log (prob u i) = jump u v i - shift u v := by
  unfold prob jump shift
  rw [log_div (exp_pos _).ne' (zpos v).ne', log_div (exp_pos _).ne' (zpos u).ne',
      log_exp, log_exp]
  ring

theorem half_dot (u v : I → ℝ) (b : ℝ) :
    sym u v = (∑ i, (prob v i - prob u i)*(jump u v i-b))/2 := by
  unfold sym kl
  rw [← sum_add_distrib]
  congr 1
  calc
    _ = ∑ i, ((prob v i-prob u i)*(jump u v i-b) +
        (prob v i-prob u i)*(b-shift u v)) := by
      refine sum_congr rfl fun i _ => ?_
      rw [← neg_sub (log (prob v i)), logchange]
      ring
    _ = _ := by rw [sum_add_distrib, ← sum_mul, sum_sub_distrib, unit, unit, sub_self,
      zero_mul, add_zero]

theorem chord (u v : I → ℝ) (i : I) :
    wt u v i*(jump u v i-shift u v) = prob v i-prob u i := by
  rw [← logchange]
  exact lm_secant (ppos u i) (ppos v i)

theorem balanced (u v : I → ℝ) :
    ∑ i, wt u v i*(jump u v i-shift u v) = 0 := by
  simp only [chord, sum_sub_distrib, unit, sub_self]

theorem wt_pos (u v : I → ℝ) (i : I) : 0 < wt u v i :=
  lt_of_lt_of_le (lt_min (ppos u i) (ppos v i)) (lm_bounds (ppos u i) (ppos v i)).1

theorem mass (u v : I → ℝ) : (0 < ∑ i, wt u v i) ∧ (∑ i, wt u v i) ≤ 1 := by
  refine ⟨sum_pos (fun i _ => wt_pos u v i) univ_nonempty, ?_⟩
  calc
    _ ≤ ∑ i, (prob u i + prob v i)/2 :=
      sum_le_sum fun i _ => (lm_bounds (ppos u i) (ppos v i)).2
    _ = 1 := by
      simp only [div_eq_mul_inv, ← sum_mul, sum_add_distrib, unit]
      norm_num

theorem weighted_center (u v : I → ℝ) :
    shift u v = mean (wt u v) (jump u v) / (∑ i, wt u v i) := by
  have h := balanced u v
  simp only [mul_sub, sum_sub_distrib, ← sum_mul] at h
  rw [eq_div_iff (mass u v).1.ne', mul_comm, mean]
  exact (sub_eq_zero.mp h).symm

theorem logmean_identity (u v : I → ℝ) :
    sym u v = energy (wt u v) (jump u v) (shift u v)/2 := by
  rw [half_dot u v (shift u v)]
  unfold energy
  congr 1
  refine sum_congr rfl fun i _ => ?_
  rw [← chord]
  ring

omit [Nonempty I] in
theorem minimum (w d : I → ℝ) (b a : ℝ) (hw : ∀ i, 0 ≤ w i)
    (hb : ∑ i, w i * (d i-b) = 0) : energy w d b ≤ energy w d a := by
  have h : energy w d a = energy w d b + 2*(b-a)*(∑ i, w i*(d i-b)) +
      (∑ i, w i)*(b-a)^2 := by
    unfold energy
    rw [mul_sum, sum_mul, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [h,hb,mul_zero,add_zero]
  exact le_add_of_nonneg_right (mul_nonneg (sum_nonneg fun i _ => hw i) (sq_nonneg _))

theorem spread (w d : I → ℝ) (b : ℝ) (hw : ∀ i, 0 ≤ w i)
    (hs : (∑ i, w i) ≤ 1) (hb : ∑ i, w i * (d i-b) = 0) :
    energy w d b / 2 ≤ centerSq d / 4 := by
  classical
  obtain ⟨i,_,lo⟩ := exists_min_image univ d univ_nonempty
  obtain ⟨j,_,hi⟩ := exists_max_image univ d univ_nonempty
  let a := (d i+d j)/2
  have h : energy w d a ≤ ((d j-d i)/2)^2 := by
    calc
      _ ≤ ∑ k, w k * ((d j-d i)/2)^2 := by
        refine sum_le_sum fun k hk => mul_le_mul_of_nonneg_left ?_ (hw k)
        unfold a
        linarith [mul_nonneg (sub_nonneg.mpr (lo k hk)) (sub_nonneg.mpr (hi k hk))]
      _ ≤ _ := by
        rw [← sum_mul]
        exact mul_le_of_le_one_left (sq_nonneg _) hs
  have q : (d j-d i)^2 ≤ 2*centerSq d := by
    by_cases he : i = j
    · rw [he, sub_self]
      have nn : 0 ≤ centerSq d := sum_nonneg fun _ _ => sq_nonneg _
      linarith
    · have p : (d i-center d)^2+(d j-center d)^2 ≤ centerSq d := by
        unfold centerSq
        rw [← sum_pair (f := fun k => (d k-center d)^2) he]
        exact sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => sq_nonneg _)
      linarith [sq_nonneg (d i + d j - 2*center d)]
  linarith [minimum w d b a hw hb]

theorem symmetric_bound (u v : I → ℝ) :
    0 ≤ sym u v ∧ sym u v ≤ centerSq (jump u v)/4 := by
  rw [logmean_identity]
  exact ⟨div_nonneg (sum_nonneg fun i _ => mul_nonneg (wt_pos u v i).le (sq_nonneg _))
      (by norm_num),
    spread _ _ _ (fun i => (wt_pos u v i).le) (mass u v).2 (balanced u v)⟩

theorem fisher_bound (u d : I → ℝ) :
    0 ≤ fisher u d ∧ fisher u d ≤ centerSq d/4 := by
  unfold fisher
  refine ⟨div_nonneg (sum_nonneg fun i _ => mul_nonneg (ppos u i).le (sq_nonneg _))
      (by norm_num), spread _ _ _ (fun i => (ppos u i).le) (unit u).le ?_⟩
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, unit, one_mul, mean, sub_self]

theorem zero_iff (u v : I → ℝ) :
    sym u v = 0 ↔ ∃ b : ℝ, ∀ i, jump u v i = b := by
  constructor
  · intro h
    rw [logmean_identity, div_eq_zero_iff] at h
    have e := h.resolve_right (by norm_num)
    unfold energy at e
    rw [sum_eq_zero_iff_of_nonneg (fun i _ => mul_nonneg (wt_pos u v i).le (sq_nonneg _))] at e
    exact ⟨shift u v, fun i => sub_eq_zero.mp (sq_eq_zero_iff.mp
      ((mul_eq_zero.mp (e i (mem_univ i))).resolve_left (wt_pos u v i).ne'))⟩
  · rintro ⟨b,h⟩
    rw [half_dot u v b]
    simp [h]

theorem half_centered (u v : I → ℝ) :
    sym u v = (∑ i, (prob v i - prob u i)*jump u v i)/2 := by
  simpa only [sub_zero] using half_dot u v 0

theorem center_balance (d : I → ℝ) : ∑ i, (1:ℝ) * (d i-center d) = 0 := by
  have n : (Fintype.card I:ℝ) ≠ 0 := by positivity
  simp only [one_mul, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, center]
  rw [mul_div_cancel₀ _ n, sub_self]

theorem lower_bound (u v : I → ℝ) (r : ℝ) (hr : 0 ≤ r)
    (hu : ∀ i, r ≤ prob u i) (hv : ∀ i, r ≤ prob v i) :
    r * centerSq (jump u v)/2 ≤ sym u v := by
  have h := minimum (fun _ : I => (1:ℝ)) (jump u v) (center (jump u v))
    (shift u v) (fun _ => zero_le_one) (center_balance _)
  simp only [energy, one_mul] at h
  rw [logmean_identity]
  apply div_le_div_of_nonneg_right _ (by norm_num : (0:ℝ) ≤ 2)
  refine le_trans (mul_le_mul_of_nonneg_left h hr) ?_
  rw [mul_sum]
  unfold energy
  exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right
    ((le_min (hu i) (hv i)).trans (lm_bounds (ppos u i) (ppos v i)).1) (sq_nonneg _)

theorem kl_nonnegative (u v : I → ℝ) : 0 ≤ kl u v := by
  have h (i : I) : prob u i - prob v i ≤ prob u i * (log (prob u i)-log (prob v i)) := by
    have h := mul_le_mul_of_nonneg_left
      (log_le_sub_one_of_pos (div_pos (ppos v i) (ppos u i))) (ppos u i).le
    rw [log_div (ppos v i).ne' (ppos u i).ne', mul_sub _ (_ / _),
      mul_div_cancel₀ _ (ppos u i).ne'] at h
    linarith
  have q := sum_le_sum (s := univ) (fun i _ => h i)
  rw [sum_sub_distrib, unit, unit, sub_self] at q
  exact q

theorem symmetric_per_step (u v : I → ℝ) (s : ℝ) (hs : 0 < s) :
    sym u v / s^2 ≤ (Real.sqrt (centerSq (jump u v)) / s)^2 / 4 := by
  have h : 0 ≤ centerSq (jump u v) := sum_nonneg fun _ _ => sq_nonneg _
  rw [div_pow, Real.sq_sqrt h, div_right_comm _ (s^2) 4]
  exact div_le_div_of_nonneg_right (symmetric_bound u v).2 (by positivity)

def entropy (u : I → ℝ) := -(∑ i, prob u i * log (prob u i))

theorem entropy_chord (u v : I → ℝ) :
    entropy v - entropy u + (∑ i, (prob v i-prob u i)*(u i+v i))/2 =
      (kl u v-kl v u)/2 := by
  have h : ∀ i, log (prob u i) = u i-log (Z u) := by
    intro i
    rw [prob, log_div (exp_pos _).ne' (zpos u).ne', log_exp]
  have j : ∀ i, log (prob v i) = v i-log (Z v) := by
    intro i
    rw [prob, log_div (exp_pos _).ne' (zpos v).ne', log_exp]
  unfold entropy kl
  simp only [h,j,sub_mul,mul_sub,mul_add,sum_sub_distrib,sum_add_distrib,← sum_mul, unit]
  ring

theorem entropy_error (u v : I → ℝ) :
    |entropy v - entropy u + (∑ i, (prob v i-prob u i)*(u i+v i))/2| ≤ sym u v := by
  rw [entropy_chord, sym, abs_le]
  constructor <;> linarith [kl_nonnegative u v, kl_nonnegative v u]

end
end FunctionStep
#print axioms FunctionStep.trapezoid
#print axioms FunctionStep.lm_comm
#print axioms FunctionStep.lm_lt_case
#print axioms FunctionStep.lm_bounds
#print axioms FunctionStep.lm_secant
#print axioms FunctionStep.zpos
#print axioms FunctionStep.ppos
#print axioms FunctionStep.unit
#print axioms FunctionStep.logchange
#print axioms FunctionStep.half_dot
#print axioms FunctionStep.chord
#print axioms FunctionStep.balanced
#print axioms FunctionStep.wt_pos
#print axioms FunctionStep.mass
#print axioms FunctionStep.weighted_center
#print axioms FunctionStep.logmean_identity
#print axioms FunctionStep.minimum
#print axioms FunctionStep.spread
#print axioms FunctionStep.symmetric_bound
#print axioms FunctionStep.fisher_bound
#print axioms FunctionStep.zero_iff
#print axioms FunctionStep.half_centered
#print axioms FunctionStep.center_balance
#print axioms FunctionStep.lower_bound
#print axioms FunctionStep.kl_nonnegative
#print axioms FunctionStep.symmetric_per_step
#print axioms FunctionStep.entropy_chord
#print axioms FunctionStep.entropy_error
