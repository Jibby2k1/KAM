import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

open Real
namespace Entropy
noncomputable section
def loss (m : ℝ) := log (1 + exp (-m))
def H (p : ℝ) := -(p*log p + (1-p)*log (1-p))

theorem complement (p : ℝ) : H (1-p) = H p := by
  unfold H
  rw [sub_sub_cancel]
  ring

theorem variational (p m : ℝ) (hp : 0 < p) (hq : p < 1) :
    H p - p*m ≤ loss m := by
  let Z := 1 + exp (-m)
  have hz : 0 < Z := by unfold Z; positivity
  have hq' : 0 < 1-p := by linarith
  have a := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos
    (show 0 < exp (-m) / (Z*p) by positivity)) hp.le
  have b := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos
    (show 0 < 1 / (Z*(1-p)) by positivity)) hq'.le
  have e : p*(exp (-m)/(Z*p)-1)+(1-p)*(1/(Z*(1-p))-1)=0 := by
    field_simp
    unfold Z
    ring
  rw [log_div (by positivity) (by positivity), log_exp,
      log_mul (by positivity) (by positivity)] at a
  rw [log_div (by positivity) (by positivity), log_one,
      log_mul (by positivity) (by positivity)] at b
  change H p - p*m ≤ log Z
  unfold H
  linarith only [a,b,e]

theorem per_example (p s u : ℝ) (hp : 0 < p) (hq : p < 1)
    (lo : p ≤ s) (hi : s ≤ 1-p) :
    H p - p*(1-p)*u ≤ loss (s*u) := by
  rcases le_total 0 u with h|h
  · have a := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hi hp.le) h
    linarith [variational p (s*u) hp hq]
  · have a := mul_le_mul_of_nonpos_right
      (mul_le_mul_of_nonneg_left lo (show 0 ≤ 1-p by linarith)) h
    have b := variational (1-p) (s*u) (by linarith) (by linarith)
    rw [complement] at b
    linarith

end
end Entropy
#print axioms Entropy.complement
#print axioms Entropy.variational
#print axioms Entropy.per_example

namespace Entropy
noncomputable section
variable {ι : Type} [Fintype ι]

theorem finite_bound (w u s : ι → ℝ) (p : ℝ) (hp : 0 < p) (hq : p < 1)
    (hw : ∀ i, 0 ≤ w i) (one : ∑ i, w i = 1)
    (lo : ∀ i, p ≤ s i) (hi : ∀ i, s i ≤ 1-p) :
    H p - p*(1-p)*(∑ i, w i*u i) ≤ ∑ i, w i*loss (s i*u i) := by
  calc
    _ = (∑ i, w i)*H p - p*(1-p)*(∑ i, w i*u i) := by rw [one,one_mul]
    _ = ∑ i, w i * (H p - p*(1-p)*u i) := by
      rw [Finset.sum_mul,Finset.mul_sum,← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ ≤ _ := by
      apply Finset.sum_le_sum
      intro i _
      exact mul_le_mul_of_nonneg_left (per_example p _ _ hp hq (lo i) (hi i)) (hw i)

theorem interval (l r t u : ℝ) (hl : 0 < l) (ht : l ≤ t) (hr : t ≤ r) :
    H (l/(l+r)) - (l*r/(l+r))*u ≤ loss (t*u) := by
  have h : 0 < l+r := by linarith
  have a := per_example (l/(l+r)) (t/(l+r)) ((l+r)*u)
    (by positivity) ((div_lt_one h).mpr (by linarith))
    (div_le_div_of_nonneg_right ht h.le)
    (by rw [le_sub_iff_add_le,← add_div]; exact (div_le_one h).mpr (by linarith))
  rw [show t/(l+r)*((l+r)*u) = t*u by field_simp,
      show l/(l+r)*(1-l/(l+r))*((l+r)*u) = l*r/(l+r)*u by field_simp; ring] at a
  exact a

theorem three_points (a b l m r : ℝ) (hl : 1/2 ≤ l) (hl' : l ≤ 3/2)
    (hm : 1/2 ≤ m) (hm' : m ≤ 3/2) (hr : 1/2 ≤ r) (hr' : r ≤ 3/2) :
    H (1/4) ≤ (loss (l*(a-b))+2*loss (m*(-a))+loss (r*(a+b)))/4 := by
  have i := interval _ _ _ (a-b) (by norm_num) hl hl'
  have j := interval _ _ _ (-a) (by norm_num) hm hm'
  have k := interval _ _ _ (a+b) (by norm_num) hr hr'
  norm_num at i j k
  norm_num
  linarith

end
end Entropy
#print axioms Entropy.finite_bound
#print axioms Entropy.interval
#print axioms Entropy.three_points

namespace Entropy
noncomputable section

theorem loss_shift (a b e : ℝ) (he : 0 ≤ e) (h : b ≤ a+e) :
    loss a ≤ loss b + e := by
  apply exp_le_exp.mp
  unfold loss
  rw [exp_add, exp_log (by positivity),exp_log (by positivity),add_mul,
    one_mul,← exp_add]
  exact add_le_add (one_le_exp_iff.mpr he) (exp_le_exp.mpr (by linarith))

theorem entropy_value : (loss (-log 3) + 3*loss (log 3))/4 = H (1/4) := by
  unfold loss H
  rw [neg_neg,exp_log (by norm_num : (0:ℝ)<3),exp_neg,exp_log (by norm_num : (0:ℝ)<3)]
  rw [show (1:ℝ)+3=4 by norm_num,show (1:ℝ)+(3:ℝ)⁻¹=4/3 by norm_num,
      show (1:ℝ)-1/4=3/4 by norm_num]
  rw [log_div (by norm_num) (by norm_num),log_div (by norm_num) (by norm_num),
    log_div (by norm_num) (by norm_num), log_one]
  ring

def temp (v : ℝ) := 1+v/(2*(1+|v|))

theorem temp_range (v : ℝ) : 1/2 ≤ temp v ∧ temp v ≤ 3/2 := by
  unfold temp
  have e : 0 < 2*(1+|v|) := by positivity
  rw [← sub_le_iff_le_add',← le_sub_iff_add_le',le_div_iff₀ e,div_le_iff₀ e]
  constructor
  · linarith [neg_abs_le v]
  · linarith [le_abs_self v]

def exampleRisk (v : ℝ) :=
  (loss (temp (-v)*(-2*log 3)) + 2*loss (temp v*(2/3*log 3)) +
    loss (temp (3*v)*(2/3*log 3)))/4

theorem approach (v : ℝ) (hv : 0 < v) :
    exampleRisk v ≤ H (1/4) + log 3/(1+v) := by
  have hp := log_pos (show (1:ℝ)<3 by norm_num)
  have e : 0 ≤ log 3/(1+v) := by positivity
  have l := loss_shift (temp (-v)*(-2*log 3)) (-log 3) _ e (by
    unfold temp
    rw [abs_neg,abs_of_pos hv]
    apply le_of_eq
    field_simp
    ring)
  have a (u : ℝ) (hu : v ≤ u) :
      loss (temp u*(2/3*log 3)) ≤ loss (log 3) + log 3/(1+v) := by
    have p : 0 < u := by linarith
    apply loss_shift _ _ _ e
    have b : log 3/(1+u) ≤ log 3/(1+v) :=
      div_le_div_of_nonneg_left hp.le (by positivity) (by linarith)
    apply le_trans _ (add_le_add_left b _)
    unfold temp
    rw [abs_of_pos p]
    field_simp
    apply (le_div_iff₀ (by positivity : 0 < (1+u)*3)).mpr; nlinarith
  unfold exampleRisk
  linarith [entropy_value, a v le_rfl, a (3*v) (by linarith)]

end
end Entropy
#print axioms Entropy.loss_shift
#print axioms Entropy.entropy_value
#print axioms Entropy.temp_range
#print axioms Entropy.approach

namespace Entropy
noncomputable section
theorem sharp (ε : ℝ) (he : 0 < ε) :
    ∃ v : ℝ, 0 < v ∧ H (1/4) ≤ exampleRisk v ∧ exampleRisk v < H (1/4)+ε := by
  let v := log 3/ε
  have hp := log_pos (show (1:ℝ)<3 by norm_num)
  have hv : 0 < v := by unfold v; positivity
  refine ⟨v,hv,?_,?_⟩
  · have l := temp_range (-v)
    have m := temp_range v
    have r := temp_range (3*v)
    have a := three_points (-(2/3*log 3)) (4/3*log 3) _ _ _ l.1 l.2 m.1 m.2 r.1 r.2
    rw [show -(2/3*log 3)-4/3*log 3 = -2*log 3 by ring,
      show -(2/3*log 3)+4/3*log 3=2/3*log 3 by ring,neg_neg] at a
    exact a
  · apply lt_of_le_of_lt (approach v hv)
    apply add_lt_add_left
    apply (div_lt_iff₀ (by positivity : 0 < 1+v)).mpr
    have d : ε*v=log 3 := by unfold v; field_simp
    linarith
end
end Entropy
#print axioms Entropy.sharp
