import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
The four equal-weight signs are +,−,−,+. Losses are ideal real softplus.
No assumption on the architecture producing the four logit gaps.
-/
namespace DirectSupervision
noncomputable section
open Real

def softplus (x : ℝ) := log (1 + exp x)
def evenCost (x : ℝ) := log (exp (x/2) + exp (-(x/2)))
def slope (x : ℝ) := (exp (x/2) - exp (-(x/2))) / (2*(exp (x/2) + exp (-(x/2))))
def D (w x y z : ℝ) := (w-x-y+z)/4
def loss (w x y z : ℝ) := (softplus (-w)+softplus x+softplus y+softplus (-z))/4
def active (w x y z : ℝ) := w ≠ 0 ∨ x ≠ 0 ∨ y ≠ 0 ∨ z ≠ 0

theorem even_neg (x : ℝ) : evenCost (-x) = evenCost x := by
  unfold evenCost
  rw [neg_div,neg_neg,add_comm]

theorem split (x : ℝ) : softplus x = evenCost x + x/2 := by
  have h : (exp (x/2)+exp (-(x/2)))*exp (x/2) = 1 + exp x := by
    rw [add_mul, ← Real.exp_add, ← Real.exp_add, neg_add_cancel,Real.exp_zero,
        show x/2+x/2=x by ring,add_comm]
  unfold softplus evenCost
  rw [← h,Real.log_mul (add_pos (exp_pos _) (exp_pos _)).ne' (exp_pos _).ne',Real.log_exp]

theorem identity (w x y z : ℝ) :
    loss w x y z = (evenCost w+evenCost x+evenCost y+evenCost z)/4 - D w x y z / 2 := by
  simp only [loss,D,split,even_neg]
  ring

theorem even_abs (x : ℝ) : evenCost |x| = evenCost x := by
  rcases le_total 0 x with h|h
  · rw [abs_of_nonneg h]
  · rw [abs_of_nonpos h,even_neg]

theorem strict_cost {s t : ℝ} (h : |s| < |t|) : evenCost s < evenCost t := by
  rw [← even_abs s,← even_abs t]
  apply Real.log_lt_log (add_pos (exp_pos _) (exp_pos _))
  have a := Real.exp_lt_exp.mpr (show |s|/2 < |t|/2 by linarith)
  have b := Real.exp_lt_exp.mpr (show -(|s|/2)-|t|/2 < 0 by linarith [abs_nonneg s])
  rw [exp_zero] at b
  have p := mul_pos (sub_pos.mpr a) (sub_pos.mpr b)
  rw [sub_mul,mul_sub,mul_sub,mul_one,mul_one,← Real.exp_add,← Real.exp_add,
    show |t|/2+(-(|s|/2)-|t|/2) = -(|s|/2) by ring,
    show |s|/2+(-(|s|/2)-|t|/2) = -(|t|/2) by ring] at p
  linarith

theorem scale_D (t w x y z : ℝ) :
    D (t*w) (t*x) (t*y) (t*z) = t*D w x y z := by unfold D; ring

theorem strict_shrink {t w x y z : ℝ} (ht : 0 ≤ t) (hu : t < 1)
    (hd : D w x y z = 0) (ha : active w x y z) :
    loss (t*w) (t*x) (t*y) (t*z) < loss w x y z := by
  have smaller (r : ℝ) (h : r ≠ 0) : evenCost (t*r) < evenCost r := by
    apply strict_cost
    rw [abs_mul,abs_of_nonneg ht]
    simpa using mul_lt_mul_of_pos_right hu (abs_pos.mpr h)
  have weak (r : ℝ) : evenCost (t*r) ≤ evenCost r := by
    by_cases h : r = 0
    · simp [h]
    exact (smaller r h).le
  rw [identity,identity,scale_D,hd]
  rcases ha with h|h|h|h
  · linarith [smaller w h,weak x,weak y,weak z]
  · linarith [weak w,smaller x h,weak y,weak z]
  · linarith [weak w,weak x,smaller y h,weak z]
  · linarith [weak w,weak x,weak y,smaller z h]

theorem zero_loss : loss 0 0 0 0 = log 2 := by
  norm_num [loss,softplus]
  ring

theorem strict_minimum {w x y z : ℝ} (hd : D w x y z = 0) (ha : active w x y z) :
    log 2 < loss w x y z := by
  simpa only [zero_mul,zero_loss] using strict_shrink (t:=0) le_rfl zero_lt_one hd ha

/-- Loss strictly below log 2 forces a positive interaction, quantitatively. -/
theorem interaction_bound (w x y z : ℝ) :
    2*(log 2 - loss w x y z) ≤ D w x y z := by
  have low (r : ℝ) : evenCost 0 ≤ evenCost r := by
    by_cases h : r = 0
    · rw [h]
    exact (strict_cost (show |(0:ℝ)| < |r| by rw [abs_zero]; exact abs_pos.mpr h)).le
  have h := zero_loss
  rw [identity] at h ⊢
  have h0 : D 0 0 0 0 = 0 := by norm_num [D]
  linarith [low w,low x,low y,low z]

theorem positive_log {a : ℝ} (ha : 0 < a) : HasDerivAt Real.log a⁻¹ a := by
  have he : HasDerivAt Real.exp a (Real.log a) := by
    simpa only [Real.exp_log ha] using Real.hasDerivAt_exp (Real.log a)
  apply HasDerivAt.of_local_left_inverse (Real.continuousAt_log ha.ne') he ha.ne'
  exact (lt_mem_nhds ha).mono (fun _ h => Real.exp_log h)

theorem even_derivative (x : ℝ) : HasDerivAt evenCost (slope x) x := by
  have h := (hasDerivAt_id' x).div_const (2:ℝ)
  have s := h.exp.fun_add h.fun_neg.exp
  have hp := add_pos (exp_pos (x/2)) (exp_pos (-(x/2)))
  convert (positive_log hp).comp x s using 1
  unfold slope
  field_simp [hp.ne']
  ring

/-- Along any differentiable parameter path, the gradient has a
    confidence component and the derivative of the interaction. -/
theorem path_gradient {t a b c d : ℝ} {w x y z : ℝ → ℝ}
    (hw : HasDerivAt w a t) (hx : HasDerivAt x b t)
    (hy : HasDerivAt y c t) (hz : HasDerivAt z d t) :
    HasDerivAt (fun r => loss (w r) (x r) (y r) (z r))
      ((slope (w t)*a+slope (x t)*b+slope (y t)*c+slope (z t)*d)/4 - D a b c d / 2) t := by
  have g := (((((even_derivative _).comp t hw).fun_add ((even_derivative _).comp t hx)).fun_add
               ((even_derivative _).comp t hy)).fun_add ((even_derivative _).comp t hz)).div_const (4:ℝ)
  have k := ((((hw.fun_sub hx).fun_sub hy).fun_add hz).div_const (4:ℝ)).div_const (2:ℝ)
  simp only [identity,D]
  exact g.fun_sub k

theorem radial_term {r : ℝ} (h : r ≠ 0) : 0 < slope r * r := by
  have hp := mul_pos (by norm_num : (0:ℝ)<2) (add_pos (exp_pos (r/2)) (exp_pos (-(r/2))))
  unfold slope
  rcases lt_or_gt_of_ne h with hr | hr
  · exact mul_pos_of_neg_of_neg
      (div_neg_of_neg_of_pos (sub_neg.mpr (Real.exp_lt_exp.mpr (by linarith))) hp) hr
  · exact mul_pos (div_pos (sub_pos.mpr (Real.exp_lt_exp.mpr (by linarith))) hp) hr

/-- At a nonzero null quartet the scale derivative is strictly positive.
    Decreasing the scale is a descent direction with no interaction. -/
theorem scale_gradient {w x y z : ℝ} (hd : D w x y z = 0) (ha : active w x y z) :
    0 < deriv (fun t => loss (t*w) (t*x) (t*y) (t*z)) 1 := by
  have path (r : ℝ) : HasDerivAt (fun t => t*r) r 1 := by
    simpa only [one_mul] using (hasDerivAt_id' (1:ℝ)).mul_const r
  have weak (r : ℝ) : 0 ≤ slope r * r := by
    by_cases h : r = 0
    · simp [h]
    exact (radial_term h).le
  rw [(path_gradient (path w) (path x) (path y) (path z)).deriv]
  simp only [one_mul,hd]
  rcases ha with h|h|h|h
  · linarith [radial_term h,weak x,weak y,weak z]
  · linarith [weak w,radial_term h,weak y,weak z]
  · linarith [weak w,weak x,radial_term h,weak z]
  · linarith [weak w,weak x,weak y,radial_term h]

#print axioms even_neg
#print axioms split
#print axioms identity
#print axioms even_abs
#print axioms strict_cost
#print axioms scale_D
#print axioms strict_shrink
#print axioms zero_loss
#print axioms strict_minimum
#print axioms interaction_bound
#print axioms positive_log
#print axioms even_derivative
#print axioms path_gradient
#print axioms radial_term
#print axioms scale_gradient
end
end DirectSupervision
