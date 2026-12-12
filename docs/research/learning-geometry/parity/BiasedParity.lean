import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/- A four-unit biased SiLU branch that realizes any requested parity logit. -/
namespace BiasedParity
noncomputable section

def silu (t : ℝ) := t / (1 + Real.exp (-t))
def pool (x y h : ℝ) :=
  silu (1+x+y+h) + silu (1+x-y-h) + silu (1-x+y-h) + silu (1-x-y+h)
def agree := silu 4
def disagree := silu (-2) + 3 * silu 2
def sign (x : ℝ) := x = 1 ∨ x = -1

theorem silu_zero : silu 0 = 0 := by simp [silu]

theorem pooled (x y h : ℝ) (hx : sign x) (hy : sign y) (hh : sign h) :
    pool x y h = if x*y*h=1 then agree else disagree := by
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> rcases hh with rfl | rfl <;>
    norm_num [pool, agree, disagree, silu_zero] <;> ring

theorem silu_alt (x : ℝ) : silu x = x * Real.exp x / (1 + Real.exp x) := by
  unfold silu
  rw [Real.exp_neg]
  have h := Real.exp_pos x
  field_simp
  ring

theorem gap_formula :
    disagree - agree =
      2*(Real.exp 2 - 1)^3 / ((1 + Real.exp 2) * (1 + Real.exp 2 ^ 2)) := by
  have e4 : Real.exp 4 = Real.exp 2 ^ 2 := by
    rw [show (4 : ℝ) = 2 + 2 by norm_num, Real.exp_add, sq]
  unfold disagree agree
  rw [silu_alt 2, silu_alt 4, e4, silu, neg_neg]
  have e := Real.exp_pos 2
  field_simp
  ring

theorem separated : 0 < disagree - agree := by
  rw [gap_formula]
  have h : 1 < Real.exp 2 := Real.one_lt_exp_iff.mpr (by norm_num)
  exact div_pos (mul_pos (by norm_num) (pow_pos (sub_pos.mpr h) _))
    (mul_pos (by linarith) (by nlinarith [sq_nonneg (Real.exp 2)]))

def query (k x y h : ℝ) :=
  k * (agree + disagree) / (disagree - agree) +
    (-2*k / (disagree - agree)) * pool x y h

theorem exact_logit (k x y h : ℝ) (hx : sign x) (hy : sign y) (hh : sign h) :
    query k x y h = k * (x*y*h) := by
  have hsign : sign (x*y*h) := by
    rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> rcases hh with rfl | rfl <;>
      norm_num [sign]
  rw [query, pooled x y h hx hy hh]
  rcases hsign with e | e <;> rw [e] <;> norm_num <;> field_simp [separated.ne'] <;> ring

def sigmoid (x : ℝ) := 1 / (1 + Real.exp (-x))

theorem exact_forecast (x y h : ℝ) (hx : sign x) (hy : sign y) (hh : sign h) :
    sigmoid (query (Real.log 9) x y h) = 1/2 + (2/5)*(x*y*h) := by
  have hsign : sign (x*y*h) := by
    rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> rcases hh with rfl | rfl <;>
      norm_num [sign]
  rw [exact_logit _ x y h hx hy hh, sigmoid]
  rcases hsign with e | e
  · rw [e, mul_one, Real.exp_neg, Real.exp_log (by norm_num)]
    norm_num
  · rw [e, mul_neg_one, neg_neg, Real.exp_log (by norm_num)]
    norm_num

#print axioms silu_zero
#print axioms pooled
#print axioms silu_alt
#print axioms gap_formula
#print axioms separated
#print axioms exact_logit
#print axioms exact_forecast
end
end BiasedParity
