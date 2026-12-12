import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The two gates are evaluated on identical targets with the same native and
memory distributions on each row. Interpolation acts on probability shares.
The weighted finite-sample conclusions require no independence assumptions.
-/
namespace CueAlignment
open Finset Filter Topology
noncomputable section

def mix (p c g : ℝ) := (1-g)*p + g*c
def change (p c a b : ℝ) := (b-a)*(c-p)/mix p c a
def cost (v : ℝ) := v - Real.log (1+v)
def inside (t : ℝ) : Prop := 0 ≤ t ∧ t ≤ 1

variable {p c a b s t v : ℝ}

theorem switch_ratio (h : 0 < mix p c a) (b t : ℝ) :
    mix p c ((1-t)*a + t*b) / mix p c a = 1 + t * change p c a b := by
  unfold change
  rw [← mul_div_assoc, add_div_eq_mul_add_div _ _ h.ne']
  unfold mix
  ring

theorem ratio_pos (ha : 0 < mix p c a) (hb : 0 < mix p c b) :
    0 < 1 + change p c a b := by
  have k := switch_ratio ha b 1
  simp only [sub_self, zero_mul, one_mul, zero_add] at k
  exact k ▸ div_pos hb ha

theorem switch_gain (ha : 0 < mix p c a) (b : ℝ) :
    Real.log (mix p c b / mix p c a) = change p c a b - cost (change p c a b) := by
  have k := switch_ratio ha b 1
  simp only [sub_self, zero_mul, one_mul, zero_add] at k
  rw [k, cost, sub_sub_cancel]

theorem cost_nonnegative (h : 0 < 1+v) : 0 ≤ cost v := by
  unfold cost
  linarith [Real.log_le_sub_one_of_pos h]

theorem cost_positive (h : 0 < 1+v) (hne : v ≠ 0) : 0 < cost v := by
  unfold cost
  linarith [Real.log_lt_sub_one_of_pos h (show 1+v ≠ 1 by intro he; apply hne; linarith)]

theorem cost_zero_iff (h : 0 < 1+v) : cost v = 0 ↔ v = 0 := by
  constructor
  · intro he
    by_contra hne
    exact (cost_positive h hne).ne' he
  · rintro rfl
    simp [cost]

theorem line_pos (h : 0 < 1+v) (ht : inside t) : 0 < 1+t*v := by
  rcases ht.1.eq_or_lt with he | hp
  · rw [← he, zero_mul, add_zero]
    exact one_pos
  linarith [ht.2, mul_pos hp h]

/-- Linear approximation at an arbitrary point, with a strict remainder
whenever the target probability changes along the step. -/
theorem tangent (h : 0 < 1+v) (hs : inside s) (ht : inside t) :
    Real.log (1+t*v) - Real.log (1+s*v) ≤ (t-s)*(v/(1+s*v)) ∧
    (s ≠ t → v ≠ 0 → Real.log (1+t*v) - Real.log (1+s*v) < (t-s)*(v/(1+s*v))) := by
  have hx := line_pos h hs
  have hy := line_pos h ht
  have k := div_pos hy hx
  have e : (1+t*v)/(1+s*v)-1 = (t-s)*(v/(1+s*v)) := by
    rw [div_sub_one hx.ne', ← mul_div_assoc]
    congr 1
    ring
  rw [← Real.log_div hy.ne' hx.ne', ← e]
  refine ⟨Real.log_le_sub_one_of_pos k, ?_⟩
  intro hn hv
  apply Real.log_lt_sub_one_of_pos k
  intro hq
  have eq := (div_eq_one_iff_eq hx.ne').mp hq
  exact hn (mul_right_cancel₀ hv (add_left_cancel eq).symm)

theorem bracket (h : 0 < 1+v) :
    v/(1+v) ≤ Real.log (1+v) ∧ Real.log (1+v) ≤ v := by
  have lo := (tangent h (s := 1) (t := 0) ⟨zero_le_one,le_rfl⟩ ⟨le_rfl,zero_le_one⟩).1
  simp only [zero_mul, one_mul, add_zero, Real.log_one, zero_sub, neg_mul] at lo
  exact ⟨by linarith, sub_nonneg.mp (cost_nonnegative h)⟩

variable {I : Type*} [Fintype I]

def gain (w V : I → ℝ) (t : ℝ) := ∑ i, w i * Real.log (1+t*V i)
def slope (w V : I → ℝ) (t : ℝ) := ∑ i, w i * (V i / (1+t*V i))
def penalty (w V : I → ℝ) := ∑ i, w i * cost (V i)

variable {w V : I → ℝ}

theorem gain_path (W P C A B : I → ℝ) (h : ∀ i, 0 < mix (P i) (C i) (A i)) (t : ℝ) :
    (∑ i, W i * Real.log (mix (P i) (C i) ((1-t)*A i+t*B i) / mix (P i) (C i) (A i))) =
      gain W (fun i => change (P i) (C i) (A i) (B i)) t := by
  unfold gain
  exact sum_congr rfl fun i _ => by rw [switch_ratio (h i)]

theorem gain_split (w V : I → ℝ) : gain w V 1 = slope w V 0 - penalty w V := by
  simp only [gain, slope, penalty, cost, zero_mul, one_mul, add_zero, div_one,
    mul_sub, sum_sub_distrib, sub_sub_cancel]

theorem penalty_eq (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, 0 < 1+V i) :
    0 ≤ penalty w V ∧ (penalty w V = 0 ↔ ∀ i, 0 < w i → V i = 0) := by
  have hh (i : I) (_ : i ∈ univ) : 0 ≤ w i * cost (V i) :=
    mul_nonneg (hw i) (cost_nonnegative (hv i))
  refine ⟨sum_nonneg hh, ?_⟩
  unfold penalty
  rw [sum_eq_zero_iff_of_nonneg hh]
  constructor
  · intro he i hi
    exact (cost_zero_iff (hv i)).mp ((mul_eq_zero.mp (he i (mem_univ i))).resolve_left hi.ne')
  · intro he i _
    rcases (hw i).eq_or_lt with e | hp
    · rw [← e, zero_mul]
    · rw [(cost_zero_iff (hv i)).mpr (he i hp), mul_zero]

theorem weighted_tangent (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, 0 < 1+V i)
    (hs : inside s) (ht : inside t) :
    gain w V t - gain w V s ≤ (t-s)*slope w V s := by
  unfold gain slope
  rw [← sum_sub_distrib, mul_sum]
  apply sum_le_sum
  intro i _
  rw [← mul_sub, mul_left_comm (t-s)]
  exact mul_le_mul_of_nonneg_left (tangent (hv i) hs ht).1 (hw i)

theorem weighted_strict (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, 0 < 1+V i)
    (hs : inside s) (ht : inside t) (hne : s ≠ t) (move : ∃ i, 0 < w i ∧ V i ≠ 0) :
    gain w V t - gain w V s < (t-s)*slope w V s := by
  unfold gain slope
  rw [← sum_sub_distrib, mul_sum]
  apply sum_lt_sum
  · intro i _
    rw [← mul_sub, mul_left_comm (t-s)]
    exact mul_le_mul_of_nonneg_left (tangent (hv i) hs ht).1 (hw i)
  · obtain ⟨i, hi, hm⟩ := move
    refine ⟨i, mem_univ i, ?_⟩
    rw [← mul_sub, mul_left_comm (t-s)]
    exact mul_lt_mul_of_pos_left ((tangent (hv i) hs ht).2 hne hm) hi

theorem gain_zero (w V : I → ℝ) : gain w V 0 = 0 := by simp [gain]

theorem finite_bracket (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, 0 < 1+V i) :
    slope w V 1 ≤ gain w V 1 ∧ gain w V 1 ≤ slope w V 0 := by
  have z : inside 0 := ⟨le_rfl,zero_le_one⟩
  have o : inside 1 := ⟨zero_le_one,le_rfl⟩
  have lo := weighted_tangent hw hv o z
  have hi := weighted_tangent hw hv z o
  rw [gain_zero] at lo hi
  constructor <;> linarith

theorem strict_bracket (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, 0 < 1+V i)
    (move : ∃ i, 0 < w i ∧ V i ≠ 0) :
    slope w V 1 < gain w V 1 ∧ gain w V 1 < slope w V 0 := by
  have z : inside 0 := ⟨le_rfl,zero_le_one⟩
  have o : inside 1 := ⟨zero_le_one,le_rfl⟩
  have lo := weighted_strict hw hv o z one_ne_zero move
  have hi := weighted_strict hw hv z o zero_ne_one move
  rw [gain_zero] at lo hi
  constructor <;> linarith

theorem no_improvement (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, 0 < 1+V i)
    (initial : slope w V 0 ≤ 0) (ht : inside t) : gain w V t ≤ 0 := by
  have bound := weighted_tangent hw hv (s := 0) ⟨le_rfl,zero_le_one⟩ ht
  rw [gain_zero, sub_zero, sub_zero] at bound
  exact bound.trans (mul_nonpos_of_nonneg_of_nonpos ht.1 initial)

theorem endpoint_best (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, 0 < 1+V i)
    (final : 0 ≤ slope w V 1) (ht : inside t) : gain w V t ≤ gain w V 1 := by
  have bound := weighted_tangent hw hv (s := 1) ⟨zero_le_one,le_rfl⟩ ht
  exact sub_nonpos.mp (bound.trans (mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr ht.2) final))

theorem endpoint_strict (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, 0 < 1+V i)
    (final : 0 < slope w V 1) (ht : 0 ≤ t) (h1 : t < 1) : gain w V t < gain w V 1 := by
  have bound := weighted_tangent hw hv (s := 1) (t := t) ⟨zero_le_one,le_rfl⟩ ⟨ht,h1.le⟩
  exact sub_neg.mp (bound.trans_lt (mul_neg_of_neg_of_pos (sub_neg.mpr h1) final))

theorem positive_log {x : ℝ} (hx : 0 < x) : HasDerivAt Real.log x⁻¹ x := by
  have he : HasDerivAt Real.exp x (Real.log x) := by
    simpa only [Real.exp_log hx] using Real.hasDerivAt_exp (Real.log x)
  apply HasDerivAt.of_local_left_inverse (Real.continuousAt_log hx.ne') he hx.ne'
  exact (lt_mem_nhds hx).mono (fun _ h => Real.exp_log h)

theorem gain_derivative (w : I → ℝ) (hv : ∀ i, 0 < 1+V i) (ht : inside t) :
    HasDerivAt (gain w V) (slope w V t) t := by
  apply HasDerivAt.fun_sum (A := fun i u => w i * Real.log (1+u*V i))
  intro i _
  have line := ((hasDerivAt_id' t).mul_const (V i)).const_add 1
  have hg := ((positive_log (line_pos (hv i) ht)).comp t line).const_mul (w i)
  simpa only [Function.comp_def, one_mul, mul_one, div_eq_mul_inv, mul_comm] using hg

theorem right_max {g : ℝ → ℝ} {z : ℝ} (hg : HasDerivAt g z 0)
    (top : ∀ a, inside a → g a ≤ g 0) : z ≤ 0 := by
  apply le_of_tendsto hg.tendsto_slope_zero_right
  filter_upwards [Ioo_mem_nhdsGT (zero_lt_one : (0:ℝ) < 1)] with u hu
  rw [zero_add, smul_eq_mul]
  exact mul_nonpos_of_nonneg_of_nonpos (inv_nonneg.mpr hu.1.le)
    (sub_nonpos.mpr (top u ⟨hu.1.le, hu.2.le⟩))

theorem initial_criterion (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, 0 < 1+V i) :
    (∀ t, inside t → gain w V t ≤ 0) ↔ slope w V 0 ≤ 0 := by
  refine ⟨?_, fun h _ ht => no_improvement hw hv h ht⟩
  intro top
  apply right_max (gain_derivative w hv ⟨le_rfl,zero_le_one⟩)
  intro t ht
  rw [gain_zero]
  exact top t ht

theorem final_criterion (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, 0 < 1+V i) :
    (∀ t, inside t → gain w V t ≤ gain w V 1) ↔ 0 ≤ slope w V 1 := by
  refine ⟨?_, fun h _ ht => endpoint_best hw hv h ht⟩
  intro top
  have line : HasDerivAt (fun u : ℝ => 1-u) (-1) 0 := (hasDerivAt_id' 0).const_sub 1
  have endD : HasDerivAt (gain w V) (slope w V 1) (1-0) := by
    rw [sub_zero]
    exact gain_derivative w hv ⟨zero_le_one,le_rfl⟩
  have hd : HasDerivAt (fun u => gain w V (1-u)) (-(slope w V 1)) 0 := by
    simpa only [Function.comp_def, mul_neg, mul_one] using endD.comp 0 line
  apply neg_nonpos.mp
  apply right_max hd
  intro t ht
  rw [sub_zero]
  exact top _ ⟨sub_nonneg.mpr ht.2, sub_le_self _ ht.1⟩

#print axioms switch_ratio
#print axioms ratio_pos
#print axioms switch_gain
#print axioms cost_nonnegative
#print axioms cost_positive
#print axioms cost_zero_iff
#print axioms line_pos
#print axioms tangent
#print axioms bracket
#print axioms gain_path
#print axioms gain_split
#print axioms penalty_eq
#print axioms weighted_tangent
#print axioms weighted_strict
#print axioms gain_zero
#print axioms finite_bracket
#print axioms strict_bracket
#print axioms no_improvement
#print axioms endpoint_best
#print axioms endpoint_strict
#print axioms positive_log
#print axioms gain_derivative
#print axioms right_max
#print axioms initial_criterion
#print axioms final_criterion
end
end CueAlignment
