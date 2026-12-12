import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

open Real
namespace RingLoss
noncomputable section

def q (x : ℝ) := exp x / (1+exp x)
def cost (p x : ℝ) := log (1+exp x) - p*x
def binary (p r : ℝ) := -(p*log r + (1-p)*log (1-r))
def kl (p r : ℝ) := p*log (p/r) + (1-p)*log ((1-p)/(1-r))

theorem pos (x : ℝ) : 0 < q x := by unfold q; positivity

theorem complement (x : ℝ) : 1-q x = 1/(1+exp x) := by
  unfold q
  field_simp
  ring

theorem negpos (x : ℝ) : 0 < 1-q x := by rw [complement]; positivity

theorem cost_eq (p x : ℝ) : cost p x = binary p (q x) := by
  unfold cost binary
  rw [complement]
  unfold q
  rw [log_div (by positivity) (by positivity),log_exp,log_div (by positivity) (by positivity),log_one]
  ring

theorem kl_eq (c x : ℝ) : kl (q c) (q x) = cost (q c) x - cost (q c) c := by
  rw [cost_eq,cost_eq]
  unfold kl binary
  rw [log_div (pos c).ne' (pos x).ne',log_div (negpos c).ne' (negpos x).ne']
  ring

theorem term (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : a-b ≤ a*log (a/b) := by
  have t := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos
    (show 0 < b/a by positivity)) ha.le
  rw [log_div hb.ne' ha.ne',mul_sub,mul_sub,mul_div_cancel₀ _ ha.ne'] at t
  rw [log_div ha.ne' hb.ne']
  linarith

theorem kl_nonneg (c x : ℝ) : 0 ≤ kl (q c) (q x) := by
  unfold kl
  linarith [term _ _ (pos c) (pos x), term _ _ (negpos c) (negpos x)]

theorem local_gap (p c x : ℝ) :
    cost p x - cost p c = kl (q c) (q x) + (q c-p)*(x-c) := by
  rw [kl_eq]
  unfold cost
  ring

variable {ι : Type} [Fintype ι]

theorem projected (p c : ℝ) (w x : ι → ℝ) (hw : ∑ i, w i = 1) :
    (∑ i, w i * cost p (x i)) - cost p c =
      (∑ i, w i * kl (q c) (q (x i))) + (q c-p)*((∑ i, w i*x i)-c) := by
  have h (i : ι) : w i * cost p (x i) = w i * kl (q c) (q (x i)) +
      (q c-p)*(w i*x i) + w i*(cost p c - (q c-p)*c) := by
    rw [show cost p (x i) = _ from eq_add_of_sub_eq (local_gap p c (x i))]
    ring
  simp only [h,Finset.sum_add_distrib,← Finset.mul_sum,← Finset.sum_mul,hw]
  ring

theorem mean_gap (p c : ℝ) (w x : ι → ℝ) (hw : ∑ i, w i = 1)
    (hc : ∑ i, w i*x i = c) :
    (∑ i, w i * cost p (x i)) - cost p c =
      ∑ i, w i * kl (q c) (q (x i)) := by
  rw [projected p c w x hw,hc,sub_self,mul_zero,add_zero]

theorem no_harm (p c : ℝ) (w x : ι → ℝ) (hw : ∑ i, w i = 1)
    (hc : ∑ i, w i*x i = c) (hn : ∀ i, 0 ≤ w i) :
    cost p c ≤ ∑ i, w i * cost p (x i) := by
  apply sub_nonneg.mp
  rw [mean_gap p c w x hw hc]
  exact Finset.sum_nonneg fun i _ => mul_nonneg (hn i) (kl_nonneg c _)

end
end RingLoss
#print axioms RingLoss.pos
#print axioms RingLoss.complement
#print axioms RingLoss.negpos
#print axioms RingLoss.cost_eq
#print axioms RingLoss.kl_eq
#print axioms RingLoss.term
#print axioms RingLoss.kl_nonneg
#print axioms RingLoss.local_gap
#print axioms RingLoss.projected
#print axioms RingLoss.mean_gap
#print axioms RingLoss.no_harm

namespace RingLoss
noncomputable section

def score (a b c d e f x y : ℝ) :=
  a + b*x + c*y + d*(2*(x^2+y^2-1)) + e*(x^2-y^2) + f*(2*x*y)

theorem four_turns (a b c d e f x y : ℝ) :
    (score a b c d e f x y + score a b c d e f (-y) x +
     score a b c d e f (-x) (-y) + score a b c d e f y (-x))/4 =
    a + d*(2*(x^2+y^2-1)) := by
  unfold score
  ring

variable {ι : Type} [Fintype ι]

theorem changing_labels (p w x : ι → ℝ) (c : ℝ) (hw : ∑ i, w i = 1)
    (hc : ∑ i, w i*x i = c) :
    (∑ i, w i * cost (p i) (x i)) - (∑ i, w i * cost (p i) c) =
    (∑ i, w i * kl (q c) (q (x i))) - (∑ i, w i * (p i * (x i-c))) := by
  have h (i : ι) : w i * cost (p i) (x i) - w i * cost (p i) c =
      w i * kl (q c) (q (x i)) - w i * (p i*(x i-c)) +
        q c * (w i*x i) - w i*(q c*c) := by
    rw [← mul_sub, local_gap]
    ring
  rw [← Finset.sum_sub_distrib]
  simp only [h, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    ← Finset.sum_mul, hc, hw]
  ring

end
end RingLoss
#print axioms RingLoss.four_turns
#print axioms RingLoss.changing_labels
