import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Memory
open Real
noncomputable section
def term (x q : ℝ) := x * (log x - log q)
def entropy (x : ℝ) := -(x * log x + (1-x)*log (1-x))
def cost (x q : ℝ) := -(x * log q + (1-x)*log (1-q))
theorem lower (x q : ℝ) (hx : 0 ≤ x) (hq : 0 < q) :
    x-q ≤ term x q := by
  unfold term
  rcases hx.eq_or_lt with e|h
  · rw [← e, zero_mul]
    linarith
  · have k := log_le_sub_one_of_pos (div_pos hq h)
    rw [log_div hq.ne' h.ne'] at k
    have z := mul_le_mul_of_nonneg_left k h.le
    rw [mul_sub x (q/x), mul_div_cancel₀ _ h.ne'] at z
    linarith
theorem optimal (x q : ℝ) (hx : 0 ≤ x) (hu : x ≤ 1)
    (hp : 0 < q) (hq : q < 1) : entropy x ≤ cost x q := by
  have a := lower x q hx hp
  have b := lower (1-x) (1-q) (by linarith) (by linarith)
  unfold term at a b
  unfold entropy cost
  linarith
theorem split (x y q a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hx : 0 ≤ x) (hu : x ≤ 1) (hy : 0 ≤ y) (hv : y ≤ 1)
    (hp : 0 < q) (hq : q < 1) (pool : a*x+b*y=(a+b)*q) :
    a*entropy x + b*entropy y ≤ (a+b)*entropy q := by
  have l := mul_le_mul_of_nonneg_left (optimal x q hx hu hp hq) ha
  have r := mul_le_mul_of_nonneg_left (optimal y q hy hv hp hq) hb
  apply (add_le_add l r).trans
  unfold cost entropy
  linarith [congrArg (fun z : ℝ => z * log q) pool,
    congrArg (fun z : ℝ => z * log (1-q)) pool]
theorem decision (coarse fine onlineCoarse onlineFine : ℝ) :
    onlineFine < onlineCoarse ↔
    (onlineFine - fine) - (onlineCoarse - coarse) < coarse - fine := by
  constructor <;> intro h <;> linarith
end
end Memory
#print axioms Memory.lower
#print axioms Memory.optimal
#print axioms Memory.split
#print axioms Memory.decision
