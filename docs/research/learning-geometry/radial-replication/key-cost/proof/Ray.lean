import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
open Finset Real
noncomputable section
namespace RowRay
variable {I : Type*} [Fintype I]
structure Row (I : Type*) [Fintype I] where
  p : I → ℝ
  pos : ∀ i, 0 < p i
  one : ∑ i, p i = 1

variable (P : Row I) (d : I → ℝ)
def mean := ∑ i, P.p i * d i
def center (i : I) := d i - mean P d
def part (s : ℝ) := ∑ i, P.p i * exp (s * d i)
def tilt (s : ℝ) (i : I) := P.p i * exp (s * d i) / part P d s
def cost (s : ℝ) := log (part P d s) - s * mean P d

theorem part_pos (s : ℝ) : 0 < part P d s := by
  have h : (univ : Finset I).Nonempty := by
    by_contra he
    have e := P.one
    rw [not_nonempty_iff_eq_empty.mp he, sum_empty] at e
    exact zero_ne_one e
  exact sum_pos (fun i _ => mul_pos (P.pos i) (exp_pos _)) h

theorem tilt_one (s : ℝ) : ∑ i, tilt P d s i = 1 := by
  unfold tilt
  simp_rw [div_eq_mul_inv]
  rw [← sum_mul, ← div_eq_mul_inv]
  exact div_self (part_pos P d s).ne'

theorem forward_kl (s : ℝ) :
    ∑ i, P.p i * (log (P.p i) - log (tilt P d s i)) = cost P d s := by
  have h (i : I) : log (P.p i) - log (tilt P d s i) =
      log (part P d s) - s * d i := by
    unfold tilt
    rw [log_div (mul_pos (P.pos i) (exp_pos _)).ne' (part_pos P d s).ne',
        log_mul (P.pos i).ne' (exp_pos _).ne', log_exp]
    ring
  simp_rw [h, mul_sub, mul_left_comm (P.p _) s]
  rw [sum_sub_distrib, ← sum_mul, P.one, one_mul, ← mul_sum]
  rfl

theorem centered (s : ℝ) :
    cost P d s = log (part P (center P d) s) := by
  have h : part P (center P d) s = part P d s / exp (s * mean P d) := by
    unfold part center
    simp_rw [mul_sub, exp_sub, ← mul_div_assoc]
    simp_rw [div_eq_mul_inv]
    rw [sum_mul]
  rw [h, log_div (part_pos P d s).ne' (exp_pos _).ne', log_exp]
  rfl

theorem zero_cost : cost P d 0 = 0 := by
  simp [cost, part, P.one]

theorem constant_cost (a s : ℝ) : cost P (fun _ => a) s = 0 := by
  unfold cost part mean
  rw [← sum_mul, ← sum_mul, P.one, one_mul, one_mul, log_exp, sub_self]

theorem zero_mean : ∑ i, P.p i * center P d i = 0 := by
  unfold center
  simp_rw [mul_sub]
  rw [sum_sub_distrib, ← sum_mul, P.one, one_mul]
  exact sub_self _

theorem above_mean (hn : ∃ i j, d i ≠ d j) : ∃ i, 0 < center P d i := by
  by_contra h
  have nonpos (i : I) : center P d i ≤ 0 := le_of_not_gt (fun hi => h ⟨i, hi⟩)
  have neg : ∃ i, center P d i < 0 := by
    by_contra h'
    have eq (i : I) : d i = mean P d := by
      exact sub_eq_zero.mp (le_antisymm (nonpos i) (le_of_not_gt (fun hi => h' ⟨i, hi⟩)))
    obtain ⟨i,j,hij⟩ := hn
    exact hij ((eq i).trans (eq j).symm)
  obtain ⟨i,hi⟩ := neg
  have lt : ∑ k, P.p k * center P d k < ∑ _k : I, (0 : ℝ) :=
    sum_lt_sum (fun k _ => mul_nonpos_of_nonneg_of_nonpos (P.pos k).le (nonpos k))
      ⟨i,mem_univ _,mul_neg_of_pos_of_neg (P.pos i) hi⟩
  simp [zero_mean] at lt

theorem strict_tangent {s t x : ℝ} (hs : 0 ≤ s) (hst : s < t) (hx : x ≠ 0) :
    exp (s*x) + (t-s)*x < exp (t*x) := by
  have a := add_one_lt_exp (mul_ne_zero (sub_pos.mpr hst).ne' hx)
  have b := mul_lt_mul_of_pos_left a (exp_pos (s*x))
  rw [← exp_add, show s*x+(t-s)*x=t*x by ring] at b
  have c : 0 ≤ (exp (s*x)-1)*((t-s)*x) := by
    rcases le_total 0 x with hp | hn
    · exact mul_nonneg (sub_nonneg.mpr (one_le_exp_iff.mpr (mul_nonneg hs hp)))
        (mul_nonneg (sub_nonneg.mpr hst.le) hp)
    · exact mul_nonneg_of_nonpos_of_nonpos
        (sub_nonpos.mpr (exp_le_one_iff.mpr (mul_nonpos_of_nonneg_of_nonpos hs hn)))
        (mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hst.le) hn)
  linarith

theorem increasing (hn : ∃ i j, d i ≠ d j) :
    StrictMonoOn (cost P d) (Set.Ici 0) := by
  intro s hs t _ hst
  rw [centered, centered P d t]
  apply log_lt_log (part_pos P _ _)
  have e : part P (center P d) s =
      ∑ i, P.p i * (exp (s*center P d i) + (t-s)*center P d i) := by
    simp_rw [mul_add, mul_left_comm (P.p _) (t-s)]
    rw [sum_add_distrib, ← mul_sum, zero_mean, mul_zero, add_zero]
    rfl
  rw [e]
  apply sum_lt_sum
  · intro i _
    apply mul_le_mul_of_nonneg_left _ (P.pos i).le
    by_cases hi : center P d i = 0
    · simp [hi]
    exact (strict_tangent hs hst hi).le
  obtain ⟨i,hi⟩ := above_mean P d hn
  exact ⟨i,mem_univ _,mul_lt_mul_of_pos_left (strict_tangent hs hst hi.ne') (P.pos i)⟩

theorem lower_bound (s : ℝ) (i : I) :
    log (P.p i) + s * center P d i ≤ cost P d s := by
  rw [centered, ← log_exp (s * center P d i)] -- rewrite the linear term
  rw [← log_mul (P.pos i).ne' (exp_pos _).ne']
  exact log_le_log (mul_pos (P.pos i) (exp_pos _))
    (single_le_sum (f := fun k => P.p k * exp (s * center P d k))
      (fun k _ => (mul_pos (P.pos k) (exp_pos _)).le) (mem_univ i))

theorem upper_bound {s M : ℝ} (hs : 0 ≤ s) (hM : ∀ i, center P d i ≤ M) :
    cost P d s ≤ s * M := by
  rw [centered, ← log_exp (s * M)]
  apply log_le_log (part_pos P _ _)
  calc
    part P (center P d) s ≤ ∑ i, P.p i * exp (s * M) :=
      sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left
        (exp_le_exp.mpr (mul_le_mul_of_nonneg_left (hM i) hs)) (P.pos i).le)
    _ = exp (s * M) := by rw [← sum_mul, P.one, one_mul]

theorem continuous_cost : Continuous (cost P d) := by
  have hc : Continuous (part P d) :=
    continuous_finset_sum univ (fun i _ => continuous_const.mul
      (continuous_exp.comp (continuous_id.mul continuous_const)))
  exact (hc.log fun s => (part_pos P d s).ne').sub (continuous_id.mul continuous_const)

theorem unique_scale (hn : ∃ i j, d i ≠ d j) {B : ℝ} (hB : 0 ≤ B) :
    ∃! s : ℝ, 0 ≤ s ∧ cost P d s = B := by
  obtain ⟨i,hi⟩ := above_mean P d hn
  let T := |B - log (P.p i)| / center P d i
  have hT : 0 ≤ T := div_nonneg (abs_nonneg _) hi.le
  have reach : B ≤ cost P d T := by
    apply le_trans _ (lower_bound P d T i)
    unfold T
    rw [div_mul_cancel₀ _ hi.ne']
    linarith [le_abs_self (B - log (P.p i))]
  obtain ⟨s,hs,hit⟩ := intermediate_value_Icc hT (continuous_cost P d).continuousOn
    (show B ∈ Set.Icc (cost P d 0) (cost P d T) from
      ⟨(zero_cost P d).le.trans hB,reach⟩)
  exact ⟨s, ⟨hs.1,hit⟩, fun _ hk => (increasing P d hn).injOn hk.1 hs.1
    (hk.2.trans hit.symm)⟩


theorem increment_bound {s t M : ℝ} (hst : s ≤ t) (hM : ∀ i, center P d i ≤ M) :
    cost P d t - cost P d s ≤ (t-s)*M := by
  have h : part P (center P d) t ≤ part P (center P d) s * exp ((t-s)*M) := by
    unfold part
    rw [sum_mul]
    apply sum_le_sum
    intro i _
    rw [mul_assoc, ← exp_add]
    apply mul_le_mul_of_nonneg_left _ (P.pos i).le
    apply exp_le_exp.mpr
    linarith [mul_le_mul_of_nonneg_left (hM i) (sub_nonneg.mpr hst)]
  have h' := log_le_log (part_pos P _ _) h
  rw [log_mul (part_pos P _ _).ne' (exp_pos _).ne', log_exp] at h'
  rw [centered, centered P d s]
  linarith

theorem logit_formula (u : I → ℝ) {Z : ℝ} (hz : 0 < Z)
    (hp : ∀ i, P.p i = exp (u i) / Z) (s : ℝ) :
    cost P d s = log (∑ i, exp (u i + s*d i)) - log Z - s * mean P d := by
  have h : ∑ i, exp (u i + s*d i) = part P d s * Z := by
    unfold part
    rw [sum_mul]
    apply sum_congr rfl
    intro i _
    rw [exp_add, hp i]
    field_simp
  rw [h, log_mul (part_pos P d s).ne' hz.ne', cost]
  ring
end RowRay
end
#print axioms RowRay.part_pos
#print axioms RowRay.tilt_one
#print axioms RowRay.forward_kl
#print axioms RowRay.centered
#print axioms RowRay.zero_cost
#print axioms RowRay.constant_cost
#print axioms RowRay.zero_mean
#print axioms RowRay.above_mean
#print axioms RowRay.strict_tangent
#print axioms RowRay.increasing
#print axioms RowRay.lower_bound
#print axioms RowRay.upper_bound
#print axioms RowRay.continuous_cost
#print axioms RowRay.unique_scale
#print axioms RowRay.increment_bound
#print axioms RowRay.logit_formula
