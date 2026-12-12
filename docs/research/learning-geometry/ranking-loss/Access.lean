import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

open Real
namespace Access
noncomputable section

def loss (m : ℝ) := log (1 + exp (-m))
def risk (l m r : ℝ) := (loss l + 2*loss m + loss r)/4

theorem tangent (u : ℝ) : log 2 - u/2 ≤ loss u := by
  apply exp_le_exp.mp
  rw [sub_eq_add_neg,exp_add,exp_log (by norm_num : (0:ℝ)<2),loss,exp_log (by positivity)]
  have e : exp (-u) = exp (-(u/2)) * exp (-(u/2)) := by
    rw [← exp_add]
    congr 1
    ring
  rw [e]
  nlinarith [sq_nonneg (exp (-(u/2)) - 1)]

def h (v : ℝ) := v/(4*(1+|v|))
theorem bounded (v : ℝ) : -(1/4) ≤ h v := by
  unfold h
  apply (le_div_iff₀ (by positivity : 0 < 4*(1+|v|))).mpr
  linarith [neg_abs_le v]

theorem product_floor (a b c d : ℝ) :
    log 2 - 1/16 ≤ risk (a-b-h (-(c-d))) (-a) (a+b-h (c+d)) := by
  unfold risk
  linarith [tangent (a-b-h (-(c-d))),tangent (-a),tangent (a+b-h (c+d)),
    bounded (-(c-d)),bounded (c+d)]

theorem floor_strict : log 12 < 4*(log 2 - 1/16) := by
  apply exp_lt_exp.mp
  rw [exp_log (by norm_num : (0:ℝ)<12), mul_sub,sub_eq_add_neg,exp_add]
  have h4 : exp (4*log 2) = 16 := by
    rw [show (4:ℝ) = (4:ℕ) by norm_num,exp_nat_mul, exp_log (by norm_num : (0:ℝ)<2)]
    norm_num
  rw [h4]
  linarith [Real.add_one_lt_exp (show -(4*(1/16):ℝ) ≠ 0 by norm_num)]

def scale (v : ℝ) := 1 + 2*h v
def temp (x : ℝ) := (7/10 * log 3 * (2*x-1))*scale (11+30*x)

theorem scale_pos (v : ℝ) : 0 < scale v := by
  unfold scale
  linarith [bounded v]

theorem impossible (a b c d : ℝ) :
    ¬ (0 < (a-b)*scale (c-d) ∧ a*scale c < 0 ∧ 0 < (a+b)*scale (c+d)) := by
  rintro ⟨l,m,r⟩
  have i := pos_of_mul_pos_left l (scale_pos _).le
  have j := neg_of_mul_neg_left m (scale_pos _).le
  have k := pos_of_mul_pos_left r (scale_pos _).le
  linarith

theorem witness_sign : temp (-1) < 0 := by
  norm_num [temp,scale,h]
  linarith [log_pos (show (1:ℝ)<3 by norm_num)]

theorem left_bound : loss (temp (-1)) ≤ log (9/2) := by
  have p := log_lt_log (by norm_num : (0:ℝ) < 3^9)
    (by norm_num : (3:ℝ)^9 < (7/2:ℝ)^8)
  rw [log_pow, log_pow] at p
  norm_num at p
  have t : -temp (-1) ≤ log (7/2) := by
    norm_num [temp,scale,h]
    linarith [log_pos (show (1:ℝ)<3 by norm_num)]
  have e := exp_le_exp.mpr t
  rw [exp_log (by norm_num : (0:ℝ)<7/2)] at e
  exact log_le_log (by positivity) (by linarith)

theorem right_bound (m : ℝ) (hm : log 3 ≤ m) : loss m ≤ log (4/3) := by
  have e := exp_le_exp.mpr (neg_le_neg hm)
  rw [exp_neg (log 3),exp_log (by norm_num : (0:ℝ)<3)] at e
  exact log_le_log (by positivity) (by linarith)

theorem witness_risk : 4*risk (temp (-1)) (-temp 0) (temp 1) < log 12 := by
  have m : log 3 ≤ -temp 0 := by
    norm_num [temp,scale,h]
    linarith [log_pos (show (1:ℝ)<3 by norm_num)]
  have r : log 3 ≤ temp 1 := by
    norm_num [temp,scale,h]
    linarith [log_pos (show (1:ℝ)<3 by norm_num)]
  have p := log_lt_log (by norm_num : (0:ℝ) < 9/2*(4/3)^3)
    (by norm_num : (9/2:ℝ)*(4/3)^3 < 12)
  rw [log_mul (by norm_num) (by norm_num),log_pow] at p
  norm_num at p
  unfold risk
  linarith [left_bound,right_bound _ m,right_bound _ r]

theorem strict_loss_separation (a b c d : ℝ) :
    risk (temp (-1)) (-temp 0) (temp 1) <
    risk (a-b-h (-(c-d))) (-a) (a+b-h (c+d)) := by
  linarith [witness_risk,floor_strict,product_floor a b c d]

def prodGap (a b c d x : ℝ) := a+b*x-h ((c+d*x)*x)

theorem product_rank : ∃ a b c d : ℝ, 0 < prodGap a b c d (-1) ∧
    prodGap a b c d 0 < 0 ∧ 0 < prodGap a b c d 1 := by
  refine ⟨-1/16,0,0,-1,?_⟩
  norm_num [prodGap,h]

theorem midpoint (u v : ℝ) : 2*loss ((u+v)/2) ≤ loss u + loss v := by
  have aux : exp (-((u+v)/2))*exp (-((u+v)/2)) = exp (-u)*exp (-v) := by
    rw [← exp_add, ← exp_add]
    congr 1
    ring
  have am : 2*exp (-((u+v)/2)) ≤ exp (-u)+exp (-v) := by
    have e : exp (-((u+v)/2)) = exp (-u/2)*exp (-v/2) := by
      rw [← exp_add]; congr 1; ring
    have d (x : ℝ) : exp (-x) = exp (-x/2)^2 := by
      rw [pow_two, ← exp_add]; congr 1; ring
    rw [e,d u,d v]
    nlinarith [sq_nonneg (exp (-u/2)-exp (-v/2))]
  apply exp_le_exp.mp
  unfold loss
  rw [two_mul, exp_add,exp_add,exp_log (by positivity),exp_log (by positivity),exp_log (by positivity)]
  nlinarith

theorem sharp_bound (a b c d : ℝ) :
    loss (1/8) ≤ risk (prodGap a b c d (-1)) (-prodGap a b c d 0) (prodGap a b c d 1) := by
  let l := prodGap a b c d (-1)
  let m := -prodGap a b c d 0
  let r := prodGap a b c d 1
  have hm : ((l+r)/2+m)/2 ≤ 1/8 := by
    simp [l,m,r,prodGap,show h 0 = 0 by norm_num [h]]
    linarith [bounded (d + -c),bounded (c+d)]
  have mono : loss (1/8) ≤ loss (((l+r)/2+m)/2) := by
    unfold loss
    apply log_le_log (by positivity)
    exact add_le_add_left (exp_le_exp.mpr (neg_le_neg hm)) _
  change loss (1/8) ≤ risk l m r
  unfold risk
  linarith [midpoint l r,midpoint ((l+r)/2) m]

theorem approach (v : ℝ) :
    let a := h (-v)/2
    risk (prodGap a 0 0 (-v) (-1)) (-prodGap a 0 0 (-v) 0) (prodGap a 0 0 (-v) 1)
      = loss (-h (-v)/2) := by
  simp [prodGap,risk,show h 0 = 0 by norm_num [h]]
  ring_nf

end
end Access
#print axioms Access.tangent
#print axioms Access.bounded
#print axioms Access.product_floor
#print axioms Access.floor_strict
#print axioms Access.witness_sign
#print axioms Access.left_bound
#print axioms Access.right_bound
#print axioms Access.witness_risk
#print axioms Access.strict_loss_separation
#print axioms Access.product_rank
#print axioms Access.scale_pos
#print axioms Access.impossible
#print axioms Access.midpoint
#print axioms Access.sharp_bound
#print axioms Access.approach

namespace Access
noncomputable section

theorem approach_margin (ε : ℝ) (hε : 0 < ε) :
    ∃ a b c d : ℝ, 1/8-ε < prodGap a b c d (-1) ∧
      1/8-ε < -prodGap a b c d 0 ∧ 1/8-ε < prodGap a b c d 1 := by
  let v := 1/ε
  have hv : 0 < v := by unfold v; positivity
  have hm : 1/8-ε < -h (-v)/2 := by
    unfold h
    rw [abs_neg,abs_of_pos hv]
    have hg : ε*v=1 := by unfold v; field_simp
    rw [show -(-v / (4 * (1 + v))) / 2 = v / (4 * (1 + v)) / 2 by ring]
    apply (lt_div_iff₀ (by norm_num : (0:ℝ)<2)).mpr
    apply (lt_div_iff₀ (by positivity : 0 < 4*(1+v))).mpr
    nlinarith
  refine ⟨h (-v)/2,0,0,-v,?_⟩
  simp [prodGap,show h 0 = 0 by norm_num [h]]
  all_goals repeat
    first | constructor | linarith

end
end Access
#print axioms Access.approach_margin
