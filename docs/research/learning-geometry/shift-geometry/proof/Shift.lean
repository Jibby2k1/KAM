import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! For raw softmax probabilities p, remove a vocabulary shift u from the logits. -/
namespace Shift
open Real Finset
noncomputable section
variable {I : Type*} [Fintype I] {p : I → ℝ}

structure Law (p : I → ℝ) : Prop where
  pos : ∀ i, 0 < p i
  total : ∑ i, p i = 1

def Z (p u : I → ℝ) := ∑ i, p i * exp (-u i)
def edit (p u : I → ℝ) (i : I) := p i * exp (-u i) / Z p u
def cost (p u : I → ℝ) (y : I) := -log (edit p u y)
def KL (p q : I → ℝ) := ∑ i, p i * (log (p i) - log (q i))
def slope (p u : I → ℝ) (y : I) := u y - ∑ i, p i * u i
def remainder (p u : I → ℝ) := KL p (edit p u)
def cross (p u v : I → ℝ) (y : I) :=
  cost p (u+v) y - cost p u y - cost p v y + cost p 0 y
def cov (p u v : I → ℝ) :=
  (∑ i, p i * (exp (-u i)*exp (-v i))) - Z p u * Z p v

variable (hp : Law p)
include hp

theorem zpos (u : I → ℝ) : 0 < Z p u := by
  have h : (univ : Finset I).Nonempty := by
    by_contra he
    have ht := hp.total
    rw [not_nonempty_iff_eq_empty.mp he,sum_empty] at ht
    norm_num at ht
  exact sum_pos (fun i _ => mul_pos (hp.pos i) (exp_pos _)) h

theorem valid (u : I → ℝ) : Law (edit p u) := by
  refine ⟨fun i => div_pos (mul_pos (hp.pos i) (exp_pos _)) (zpos hp u),?_⟩
  simp only [edit, div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ (zpos hp u).ne'

theorem baseline (y : I) : cost p 0 y = -log (p y) := by
  simp [cost,edit,Z,hp.total]

theorem exact_cost (u : I → ℝ) (y : I) :
    cost p u y = -log (p y) + u y + log (Z p u) := by
  unfold cost edit
  rw [log_div (mul_pos (hp.pos y) (exp_pos _)).ne' (zpos hp u).ne',
      log_mul (hp.pos y).ne' (exp_pos _).ne',log_exp]
  ring

theorem residual (u : I → ℝ) :
    remainder p u = (∑ i, p i * u i) + log (Z p u) := by
  have eq (i : I) : log (p i) - log (edit p u i) = u i + log (Z p u) := by
    have h := exact_cost hp u i
    unfold cost at h
    linarith
  simp only [remainder,KL,eq,mul_add,sum_add_distrib,← sum_mul,hp.total,one_mul]

theorem identity (u : I → ℝ) (y : I) :
    cost p u y - cost p 0 y = slope p u y + remainder p u := by
  rw [baseline hp,exact_cost hp,residual hp,slope]
  ring

theorem positive (q : I → ℝ) (hq : Law q) (ne : p ≠ q) : 0 < KL p q := by
  have strict (i : I) (hn : p i ≠ q i) :
      p i-q i < p i*(log (p i)-log (q i)) := by
    have h := log_lt_sub_one_of_pos (div_pos (hq.pos i) (hp.pos i))
      (fun e => hn ((div_eq_one_iff_eq (hp.pos i).ne').mp e).symm)
    rw [log_div (hq.pos i).ne' (hp.pos i).ne'] at h
    have a := mul_lt_mul_of_pos_left h (hp.pos i)
    rw [mul_sub (p i) (q i/p i),mul_div_cancel₀ _ (hp.pos i).ne'] at a
    linarith
  calc
    0 = ∑ i, (p i - q i) := by rw [sum_sub_distrib,hp.total,hq.total,sub_self]
    _ < KL p q := by
      apply sum_lt_sum
      · intro i _
        by_cases h : p i = q i
        · simp [h]
        exact (strict i h).le
      obtain ⟨i,hi⟩ := Function.ne_iff.mp ne
      exact ⟨i,mem_univ i,strict i hi⟩

theorem nonnegative (u : I → ℝ) : 0 ≤ remainder p u := by
  by_cases e : p = edit p u
  · simp [remainder,KL,← e]
  exact (positive hp _ (valid hp u) e).le

theorem zero_iff (u : I → ℝ) : remainder p u = 0 ↔ ∃ a, ∀ i, u i = a := by
  constructor
  · intro h
    have eq : p = edit p u := by
      by_contra he
      exact (positive hp _ (valid hp u) he).ne' h
    refine ⟨-log (Z p u),fun i => ?_⟩
    have hi := exact_cost hp u i
    rw [cost,← eq] at hi
    linarith
  · rintro ⟨a,h⟩
    simp only [residual hp,Z,h,← sum_mul,hp.total,one_mul,log_exp,add_neg_cancel]

theorem derivative (u : I → ℝ) (y : I) :
    HasDerivAt (fun t : ℝ => cost p (fun i => t*u i) y) (slope p u y) 0 := by
  have hz : HasDerivAt (fun t : ℝ => Z p (fun i => t*u i))
      (∑ i, p i * (-u i)) 0 := by
    apply HasDerivAt.fun_sum
    intro i _
    have line := ((hasDerivAt_id' (0:ℝ)).mul_const (u i)).neg
    have e := ((hasDerivAt_exp _).comp (0:ℝ) line).const_mul (p i)
    simpa [Function.comp_def] using e
  have hl : HasDerivAt log 1 (Z p (fun i => 0*u i)) := by
    rw [show Z p (fun i => 0*u i) = 1 by simp [Z,hp.total]]
    have he : HasDerivAt exp 1 (log 1) := by simpa using hasDerivAt_exp (0:ℝ)
    nth_rw 1 [← inv_one (G := ℝ)]
    apply HasDerivAt.of_local_left_inverse (continuousAt_log one_ne_zero) he one_ne_zero
    exact (lt_mem_nhds (zero_lt_one : (0:ℝ)<1)).mono (fun _ h => exp_log h)
  have hz' := hl.comp (0:ℝ) hz
  have line := ((hasDerivAt_id' (0:ℝ)).mul_const (u y)).const_add (-log (p y))
  simpa [Function.comp_def,exact_cost hp,slope,sub_eq_add_neg] using line.add hz'

theorem four (u v : I → ℝ) (y : I) :
    cross p u v y = remainder p (u+v) - remainder p u - remainder p v := by
  rw [cross,baseline hp]
  simp only [exact_cost hp,Pi.add_apply,residual hp,
    mul_add,sum_add_distrib]
  ring

theorem log_ratio (u v : I → ℝ) (y : I) :
    cross p u v y = log (Z p (u+v) / (Z p u * Z p v)) := by
  rw [log_div (zpos hp _).ne' (mul_pos (zpos hp _) (zpos hp _)).ne',
      log_mul (zpos hp _).ne' (zpos hp _).ne']
  rw [cross,baseline hp]
  simp only [exact_cost hp,Pi.add_apply]
  ring

omit hp in
theorem covariance (p u v : I → ℝ) :
    cov p u v = Z p (u+v) - Z p u * Z p v := by
  simp only [cov,Z,Pi.add_apply,neg_add,exp_add]

theorem cross_positive (u v : I → ℝ) (y : I) :
    0 < cross p u v y ↔ 0 < cov p u v := by
  rw [log_ratio hp,covariance,sub_pos,log_pos_iff (div_pos (zpos hp _) (mul_pos (zpos hp _) (zpos hp _))).le,
    lt_div_iff₀ (mul_pos (zpos hp _) (zpos hp _)),one_mul]

theorem cross_zero (u v : I → ℝ) (y : I) :
    cross p u v y = 0 ↔ cov p u v = 0 := by
  rw [log_ratio hp,covariance,sub_eq_zero,← exp_eq_exp,
    exp_log (div_pos (zpos hp _) (mul_pos (zpos hp _) (zpos hp _))),exp_zero,
    div_eq_one_iff_eq (mul_pos (zpos hp _) (zpos hp _)).ne']

theorem cross_negative (u v : I → ℝ) (y : I) :
    cross p u v y < 0 ↔ cov p u v < 0 := by
  rw [← not_le,← not_le]
  simp only [le_iff_eq_or_lt,eq_comm (a := (0:ℝ)),cross_zero hp,cross_positive hp]

omit hp in
theorem softmax_edit (z u : I → ℝ) (y : I) :
    edit (fun i => exp (z i) / ∑ j, exp (z j)) u y =
      exp (z y-u y) / ∑ j, exp (z j-u j) := by
  have h : 0 < ∑ j, exp (z j) := sum_pos (fun _ _ => exp_pos _) ⟨y,mem_univ _⟩
  simp only [edit,Z,sub_eq_add_neg,exp_add,div_mul_eq_mul_div]
  simp only [div_eq_mul_inv,← sum_mul]
  rw [mul_inv_rev]
  field_simp

def U (i : Fin 4) : ℝ := if i < 2 then log 2 else -log 2
def V (i : Fin 4) : ℝ := if i = 0 then log 2 else if i = 1 then -log 2 else 0

omit hp in
theorem orthogonal :
    (∑ i, U i * V i) = 0 ∧ (∑ i, (-U i)*V i) = 0 ∧
    (∑ i, U i) = 0 ∧ (∑ i, V i) = 0 := by
  rw [show (univ : Finset (Fin 4)) = {0,1,2,3} by decide]
  simp +decide [U,V]

omit hp in
theorem both_signs (y : Fin 4) :
    cross (fun _ => 1/4) U V y < 0 ∧
    0 < cross (fun _ => 1/4) (-U) V y := by
  have h : Law (fun _ : Fin 4 => (1/4:ℝ)) := by
    constructor
    · intro i; norm_num
    · norm_num
  rw [cross_negative h,cross_positive h]
  unfold cov Z
  rw [show (univ : Finset (Fin 4)) = {0,1,2,3} by decide]
  simp +decide [U,V,Real.exp_neg,Real.exp_log (by norm_num : (0:ℝ)<2)]
  norm_num

end
end Shift
#print axioms Shift.zpos
#print axioms Shift.valid
#print axioms Shift.baseline
#print axioms Shift.exact_cost
#print axioms Shift.residual
#print axioms Shift.identity
#print axioms Shift.positive
#print axioms Shift.nonnegative
#print axioms Shift.zero_iff
#print axioms Shift.derivative
#print axioms Shift.four
#print axioms Shift.log_ratio
#print axioms Shift.covariance
#print axioms Shift.cross_positive
#print axioms Shift.cross_zero
#print axioms Shift.cross_negative
#print axioms Shift.softmax_edit
#print axioms Shift.orthogonal
#print axioms Shift.both_signs
