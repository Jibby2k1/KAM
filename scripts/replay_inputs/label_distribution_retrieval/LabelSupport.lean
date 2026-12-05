import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.Prod
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

namespace LabelSupport

abbrev Table := Bool × Bool × Bool × Bool

def ones (v : Table) : ℕ :=
  v.1.toNat + v.2.1.toNat + v.2.2.1.toNat + v.2.2.2.toNat

def population : Finset Table := Finset.univ

def balanced : Finset Table := population.filter (fun v => ones v = 2)

-- For either uniform ensemble, a fixed target has equal marginal ± labels.
theorem iid_marginal :
    (population.filter (fun v => v.1)).card = 8 ∧ population.card = 16 := by decide

theorem balanced_marginal :
    (balanced.filter (fun v => v.1)).card = 3 ∧ balanced.card = 6 := by decide

-- Equality in 8/16 and 2/6 assignments gives signed cross-moments 0 and −1/3.
theorem iid_pair_equal :
    (population.filter (fun v => v.1 = v.2.1)).card = 8 := by decide

theorem balanced_pair_equal :
    (balanced.filter (fun v => v.1 = v.2.1)).card = 2 := by decide

/-- Mix IID rows with uniform balanced rows. p is the target probability,
d the IID fraction and g the signed value response. -/
theorem mixture_signal (p d g : ℝ) :
    (1-d)*(g*(p-(1-p)/3))+d*(g*p) = g*(((4-d)*p-(1-d))/3) := by
  ring

/-- Identical payloads leave no dependence on the addresses if weights sum to one. -/
theorem uniform_payload_address_invariant (x a b c d : ℝ)
    (total : a+b+c+d=1) :
    a*x+b*x+c*x+d*x=x := by
  calc
    _ = (a+b+c+d)*x := by ring
    _ = x := by rw [total, one_mul]

/-- Hold all non-target payloads fixed. A nonpositive value orientation cannot
give strictly correct choices for both target labels at the same address. -/
theorem inverted_cannot_follow_isolated_target (before g p : ℝ)
    (orientation : g ≤ 0) (weight : 0 ≤ p) :
    ¬ (before < 0 ∧ 0 < before+2*g*p) := by
  intro h
  have nonpos : 2*g*p ≤ 0 := by
    exact mul_nonpos_of_nonpos_of_nonneg (by linarith) weight
  linarith [h.1,h.2,nonpos]

/-- The logistic loss lies above its tangent at the zero margin. -/
theorem logistic_tangent (t : ℝ) :
    Real.log 2 - t/2 ≤ Real.log (1+Real.exp (-t)) := by
  have hExp : Real.exp (-t) = Real.exp (-t/2)*Real.exp (-t/2) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have hBound : 2*Real.exp (-t/2) ≤ 1+Real.exp (-t) := by
    rw [hExp]
    nlinarith [sq_nonneg (Real.exp (-t/2)-1)]
  have hLog := Real.log_le_log (by positivity) hBound
  rw [Real.log_mul (by norm_num) (Real.exp_pos _).ne', Real.log_exp] at hLog
  linarith

/-- For fair target labels with all other labels fixed, a negative payload
orientation cannot reduce mean logistic loss below the chance predictor. -/
theorem inverted_risk_floor (before g p : ℝ)
    (orientation : g ≤ 0) (weight : 0 ≤ p) :
    Real.log 2 ≤ (Real.log (1+Real.exp before) +
      Real.log (1+Real.exp (-(before+2*g*p))))/2 := by
  have left := logistic_tangent (-before)
  have right := logistic_tangent (before+2*g*p)
  have nonpos : 2*g*p ≤ 0 := by
    exact mul_nonpos_of_nonpos_of_nonneg (by linarith) weight
  simp only [neg_neg] at left
  linarith

#print axioms iid_marginal
#print axioms balanced_marginal
#print axioms iid_pair_equal
#print axioms balanced_pair_equal
#print axioms mixture_signal
#print axioms uniform_payload_address_invariant
#print axioms inverted_cannot_follow_isolated_target
#print axioms logistic_tangent
#print axioms inverted_risk_floor

end LabelSupport
