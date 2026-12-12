import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- The odd part of bias-free SiLU is linear, regardless of width. -/
namespace CubeParity
noncomputable section
open Finset

def silu (t : ℝ) := t / (1 + Real.exp (-t))
def oddGap (q : ℝ → ℝ → ℝ → ℝ) (x y h : ℝ) := q x y h - q (-x) (-y) (-h)
def triple (q : ℝ → ℝ → ℝ → ℝ) :=
  (oddGap q 1 1 1 + oddGap q 1 (-1) (-1) + oddGap q (-1) 1 (-1) +
   oddGap q (-1) (-1) 1) / 8

theorem silu_gap (t : ℝ) : silu t - silu (-t) = t := by
  unfold silu
  rw [neg_neg, Real.exp_neg]
  have h := Real.exp_pos t
  have hp : 0 < 1 + Real.exp t := by linarith
  field_simp
  ring

variable {I : Type*} [Fintype I]

def query (b d e f : ℝ) (c u v w : I → ℝ) (x y h : ℝ) :=
  b + d*x + e*y + f*h + ∑ i, c i * silu (u i*x + v i*y + w i*h)

theorem odd_query (b d e f : ℝ) (c u v w : I → ℝ) (x y h : ℝ) :
    oddGap (query b d e f c u v w) x y h =
      2*(d*x + e*y + f*h) + ∑ i, c i*(u i*x + v i*y + w i*h) := by
  unfold oddGap query
  rw [add_sub_add_comm, ← sum_sub_distrib]
  congr 1
  · ring
  · refine sum_congr rfl fun i _ => ?_
    rw [← mul_sub, show u i * -x + v i * -y + w i * -h =
          -(u i*x + v i*y + w i*h) by ring, silu_gap]

theorem triple_zero (b d e f : ℝ) (c u v w : I → ℝ) :
    triple (query b d e f c u v w) = 0 := by
  unfold triple
  simp only [odd_query, mul_add, mul_neg, mul_one, sum_add_distrib, sum_neg_distrib]
  ring

def tokenLoss (p z : ℝ) := Real.log (1 + Real.exp z) - p*z

theorem tangent (p z : ℝ) : Real.log 2 + (1/2-p)*z ≤ tokenLoss p z := by
  have h : 2 * Real.exp (z/2) ≤ 1 + Real.exp z := by
    have h' : Real.exp z = Real.exp (z/2) * Real.exp (z/2) := by
      rw [← Real.exp_add, show z/2+z/2=z by ring]
    rw [h']
    nlinarith [sq_nonneg (Real.exp (z/2)-1)]
  have he := Real.exp_pos (z/2)
  have hlog := Real.log_le_log (by linarith : 0 < 2 * Real.exp (z/2)) h
  rw [Real.log_mul (by linarith : (2:ℝ) ≠ 0) he.ne', Real.log_exp] at hlog
  unfold tokenLoss
  linarith

def pairLoss (q : ℝ → ℝ → ℝ → ℝ) (a x y h : ℝ) :=
  tokenLoss (1/2+a) (q x y h) + tokenLoss (1/2-a) (q (-x) (-y) (-h))
def parityRisk (q : ℝ → ℝ → ℝ → ℝ) (a : ℝ) :=
  (pairLoss q a 1 1 1 + pairLoss q a 1 (-1) (-1) + pairLoss q a (-1) 1 (-1) +
   pairLoss q a (-1) (-1) 1) / 8

theorem pair_lower (q : ℝ → ℝ → ℝ → ℝ) (a x y h : ℝ) :
    2*Real.log 2 - a*oddGap q x y h ≤ pairLoss q a x y h := by
  unfold oddGap pairLoss
  linarith [tangent (1/2+a) (q x y h), tangent (1/2-a) (q (-x) (-y) (-h))]

theorem risk_lower (q : ℝ → ℝ → ℝ → ℝ) (a : ℝ) :
    Real.log 2 - a * triple q ≤ parityRisk q a := by
  unfold triple parityRisk
  linarith [pair_lower q a 1 1 1, pair_lower q a 1 (-1) (-1),
            pair_lower q a (-1) 1 (-1), pair_lower q a (-1) (-1) 1]

theorem no_parity_gain (b d e f a : ℝ) (c u v w : I → ℝ) :
    Real.log 2 ≤ parityRisk (query b d e f c u v w) a := by
  have t := risk_lower (query b d e f c u v w) a
  rwa [triple_zero, mul_zero, sub_zero] at t

theorem zero_attains (a : ℝ) : parityRisk (fun _ _ _ => 0) a = Real.log 2 := by
  unfold parityRisk pairLoss tokenLoss
  simp only [Real.exp_zero, one_add_one_eq_two]
  ring

#print axioms silu_gap
#print axioms odd_query
#print axioms triple_zero
#print axioms tangent
#print axioms pair_lower
#print axioms risk_lower
#print axioms no_parity_gain
#print axioms zero_attains
end
end CubeParity
