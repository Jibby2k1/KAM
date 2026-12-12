import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.Group.MinMax
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Transport a fitted standardized affine gate to new units, including the intercept.
Control the log score of a realized token under a change in its final gate logit.
The two nonnegative component probabilities stay fixed during the change.
-/
namespace CueTransport
open Finset
noncomputable section

def feature (x m s : ℝ) := (x-m)/s
def coefficient (w s k d : ℝ) := w*d/(k*s)
def shift (w m s k b n : ℝ) := w*(n-b-k*m)/(k*s)

/-- Changing x into k*x+b+e leaves a signed residual w*e/(k*s). -/
theorem one_coordinate (w x m b n e : ℝ) {s k d : ℝ} (hs : 0 < s) (hk : 0 < k)
    (hd : 0 < d) :
    shift w m s k b n + coefficient w s k d * feature (k*x+b+e) n d =
    w * feature x m s + w*e/(k*s) := by
  unfold shift coefficient feature
  field_simp
  ring

variable {I : Type*} [Fintype I]

def linear (u : ℝ) (w x m s : I → ℝ) := u + ∑ i, w i * feature (x i) (m i) (s i)
def converted (u : ℝ) (w x m s k b n d e : I → ℝ) :=
  linear (u + ∑ i, shift (w i) (m i) (s i) (k i) (b i) (n i))
    (fun i => coefficient (w i) (s i) (k i) (d i))
    (fun i => k i * x i + b i + e i) n d

variable {s k d : I → ℝ}

theorem signed_residual (u : ℝ) (w x m b n e : I → ℝ)
    (hs : ∀ i, 0 < s i) (hk : ∀ i, 0 < k i) (hd : ∀ i, 0 < d i) :
    converted u w x m s k b n d e - linear u w x m s =
    ∑ i, w i * e i / (k i * s i) := by
  unfold converted linear
  rw [sub_eq_iff_eq_add', add_assoc, add_assoc, ← sum_add_distrib, ← sum_add_distrib]
  congr 1
  exact sum_congr rfl fun i _ => one_coordinate _ _ _ _ _ _ (hs i) (hk i) (hd i)

theorem exact_transport (u : ℝ) (w x m b n : I → ℝ)
    (hs : ∀ i, 0 < s i) (hk : ∀ i, 0 < k i) (hd : ∀ i, 0 < d i) :
    converted u w x m s k b n d (fun _ => 0) = linear u w x m s := by
  apply sub_eq_zero.mp
  simpa using signed_residual u w x m b n (fun _ => 0) hs hk hd

def deploy (offset strength cap t : ℝ) := offset + strength * min (max t (-cap)) cap

theorem deploy_bound (o a c x y : ℝ) :
    |deploy o a c x - deploy o a c y| ≤ |a| * |x-y| := by
  unfold deploy
  rw [add_sub_add_left_eq_sub, ← mul_sub, abs_mul]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg a)
  have h := abs_min_sub_min_le_max (max x (-c)) c (max y (-c)) c
  rw [sub_self, abs_zero, max_eq_left (abs_nonneg (max x (-c) - max y (-c)))] at h
  exact h.trans (abs_max_sub_max_le_abs _ _ _)

def gate (t : ℝ) := Real.exp t / (1+Real.exp t)
def prob (p c t : ℝ) := (1-gate t)*p + gate t*c
def score (p c t : ℝ) := Real.log (prob p c t)
def sensitivity (p c : ℝ) := |c-p| / (p+c+2*Real.sqrt p*Real.sqrt c)
def grad (p c t : ℝ) :=
  (c-p)*Real.exp t / ((p+c*Real.exp t)*(1+Real.exp t))

structure Valid (p c : ℝ) : Prop where
  native : 0 ≤ p
  memory : 0 ≤ c
  total : 0 < p+c

variable {p c : ℝ}

theorem numerator_pos (h : Valid p c) (t : ℝ) : 0 < p + c * Real.exp t := by
  rcases h.memory.eq_or_lt with e | hc
  · rw [← e, zero_mul, add_zero]
    linarith [h.total]
  exact add_pos_of_nonneg_of_pos h.native (mul_pos hc (Real.exp_pos t))

theorem prob_formula (p c t : ℝ) :
    prob p c t = (p+c*Real.exp t)/(1+Real.exp t) := by
  have he := add_pos one_pos (Real.exp_pos t)
  unfold prob gate
  field_simp
  ring

theorem prob_pos (h : Valid p c) (t : ℝ) : 0 < prob p c t := by
  rw [prob_formula]
  exact div_pos (numerator_pos h t) (add_pos one_pos (Real.exp_pos t))

theorem positive_log {x : ℝ} (hx : 0 < x) : HasDerivAt Real.log x⁻¹ x := by
  have he : HasDerivAt Real.exp x (Real.log x) := by
    simpa only [Real.exp_log hx] using Real.hasDerivAt_exp (Real.log x)
  apply HasDerivAt.of_local_left_inverse (Real.continuousAt_log hx.ne') he hx.ne'
  exact (lt_mem_nhds hx).mono (fun _ h => Real.exp_log h)

theorem score_derivative (h : Valid p c) (t : ℝ) :
    HasDerivAt (score p c) (grad p c t) t := by
  have e := Real.hasDerivAt_exp t
  have hp := numerator_pos h t
  have he := add_pos one_pos (Real.exp_pos t)
  have ht := (positive_log hp).comp t ((e.const_mul c).const_add p)
  have hd := (positive_log he).comp t (e.const_add 1)
  have eq : score p c = fun z => Real.log (p+c*Real.exp z) - Real.log (1+Real.exp z) := by
    funext z
    rw [score, prob_formula, Real.log_div (numerator_pos h z).ne' (add_pos one_pos (Real.exp_pos z)).ne']
  rw [eq]
  convert ht.fun_sub hd using 1
  unfold grad
  field_simp
  ring

theorem scale_pos (h : Valid p c) : 0 < p+c+2*Real.sqrt p*Real.sqrt c :=
  add_pos_of_pos_of_nonneg h.total (mul_nonneg (mul_nonneg (by norm_num) (Real.sqrt_nonneg _))
    (Real.sqrt_nonneg _))

theorem sensitivity_bounds (h : Valid p c) :
    0 ≤ sensitivity p c ∧ sensitivity p c ≤ 1 := by
  unfold sensitivity
  refine ⟨div_nonneg (abs_nonneg _) (scale_pos h).le, (div_le_one (scale_pos h)).mpr ?_⟩
  have ht : 0 ≤ 2*Real.sqrt p*Real.sqrt c :=
    mul_nonneg (mul_nonneg (by norm_num) (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _)
  apply abs_le.mpr
  constructor <;> linarith [h.native,h.memory]

theorem denominator_gap (h : Valid p c) (v : ℝ) :
    (p+c*v)*(1+v) - v*(p+c+2*Real.sqrt p*Real.sqrt c) =
    (Real.sqrt p - Real.sqrt c*v)^2 := by
  rw [sub_sq, mul_pow, Real.sq_sqrt h.native, Real.sq_sqrt h.memory]
  ring

theorem grad_bound (h : Valid p c) (t : ℝ) : |grad p c t| ≤ sensitivity p c := by
  have hp := mul_pos (numerator_pos h t) (add_pos one_pos (Real.exp_pos t))
  have hv := sub_nonneg.mp ((sq_nonneg _).trans_eq (denominator_gap h (Real.exp t)).symm)
  rw [grad, sensitivity, abs_div, abs_mul, abs_of_pos (Real.exp_pos t), abs_of_pos hp,
      div_le_div_iff₀ hp (scale_pos h), mul_assoc]
  exact mul_le_mul_of_nonneg_left hv (abs_nonneg _)

theorem root_formula (h : Valid p c) :
    sensitivity p c = |Real.sqrt c - Real.sqrt p| / (Real.sqrt c + Real.sqrt p) := by
  have e : (Real.sqrt c + Real.sqrt p)^2 = p+c+2*Real.sqrt p*Real.sqrt c := by
    rw [add_sq, Real.sq_sqrt h.native, Real.sq_sqrt h.memory]
    ring
  have hr : 0 < Real.sqrt c + Real.sqrt p := by
    apply lt_of_le_of_ne (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
    intro hz
    rw [← hz, zero_pow (by norm_num)] at e
    exact (scale_pos h).ne e
  have f : c-p = (Real.sqrt c - Real.sqrt p)*(Real.sqrt c + Real.sqrt p) := by
    rw [mul_comm, ← sq_sub_sq, Real.sq_sqrt h.memory, Real.sq_sqrt h.native]
  rw [sensitivity, f, abs_mul, abs_of_pos hr, ← e]
  field_simp

theorem ordered_change (h : Valid p c) {a b : ℝ} (hab : a < b) :
    |score p c b - score p c a| ≤ sensitivity p c * |b-a| := by
  obtain ⟨t, _, ht⟩ := exists_hasDerivAt_eq_slope (score p c) (grad p c) hab
    (fun u _ => (score_derivative h u).continuousAt.continuousWithinAt)
    (fun u _ => score_derivative h u)
  have g := grad_bound h t
  rw [ht, abs_div, div_le_iff₀ (abs_pos.mpr (sub_ne_zero.mpr hab.ne'))] at g
  exact g

theorem switch_bound (h : Valid p c) (a b : ℝ) :
    |score p c b - score p c a| ≤ sensitivity p c * |b-a| := by
  rcases lt_trichotomy a b with hab | he | hba
  · exact ordered_change h hab
  · simp [he]
  · rw [abs_sub_comm (score p c b), abs_sub_comm b]
    exact ordered_change h hba

theorem unit_bound (h : Valid p c) (a b : ℝ) :
    |score p c b - score p c a| ≤ |b-a| :=
  (switch_bound h a b).trans (mul_le_of_le_one_left (abs_nonneg _) (sensitivity_bounds h).2)

theorem transport_bound (h : Valid p c) (offset strength cap u : ℝ)
    (w x m b n e : I → ℝ)
    (hs : ∀ i, 0 < s i) (hk : ∀ i, 0 < k i) (hd : ∀ i, 0 < d i) :
    |score p c (deploy offset strength cap (converted u w x m s k b n d e)) -
      score p c (deploy offset strength cap (linear u w x m s))| ≤
      sensitivity p c * (|strength| * |∑ i, w i * e i / (k i * s i)|) := by
  have err := deploy_bound offset strength cap
    (converted u w x m s k b n d e) (linear u w x m s)
  rw [signed_residual u w x m b n e hs hk hd] at err
  exact (switch_bound h _ _).trans (mul_le_mul_of_nonneg_left err (sensitivity_bounds h).1)

theorem weighted_bound (w P C A B : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (h : ∀ i, Valid (P i) (C i)) :
    |(∑ i, w i * score (P i) (C i) (B i)) - (∑ i, w i * score (P i) (C i) (A i))| ≤
    ∑ i, w i * (sensitivity (P i) (C i) * |B i - A i|) := by
  rw [← sum_sub_distrib]
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro i _
  rw [← mul_sub, abs_mul, abs_of_nonneg (hw i)]
  exact mul_le_mul_of_nonneg_left (switch_bound (h i) _ _) (hw i)

/-- For two positive components the derivative bound is attained. -/
theorem sharp_derivative (hp : 0 < p) (hc : 0 < c) :
    |grad p c (Real.log (Real.sqrt p / Real.sqrt c))| = sensitivity p c := by
  let t := Real.log (Real.sqrt p / Real.sqrt c)
  have h : Valid p c := ⟨hp.le,hc.le,add_pos hp hc⟩
  have d := mul_pos (numerator_pos h t) (add_pos one_pos (Real.exp_pos t))
  have hs := Real.sqrt_pos.mpr hc
  have ht : Real.exp t = Real.sqrt p / Real.sqrt c :=
    Real.exp_log (div_pos (Real.sqrt_pos.mpr hp) hs)
  have zero : Real.sqrt p - Real.sqrt c * Real.exp t = 0 := by
    rw [ht, mul_div_cancel₀ _ hs.ne', sub_self]
  have id := denominator_gap h (Real.exp t)
  rw [zero, zero_pow (by norm_num)] at id
  change |grad p c t| = _
  rw [grad, sensitivity, abs_div, abs_mul, abs_of_pos (Real.exp_pos t), abs_of_pos d,
      div_eq_div_iff d.ne' (scale_pos h).ne', mul_assoc, ← sub_eq_zero.mp id]

#print axioms one_coordinate
#print axioms signed_residual
#print axioms exact_transport
#print axioms deploy_bound
#print axioms numerator_pos
#print axioms prob_formula
#print axioms prob_pos
#print axioms positive_log
#print axioms score_derivative
#print axioms scale_pos
#print axioms sensitivity_bounds
#print axioms denominator_gap
#print axioms grad_bound
#print axioms root_formula
#print axioms ordered_change
#print axioms switch_bound
#print axioms unit_bound
#print axioms transport_bound
#print axioms weighted_bound
#print axioms sharp_derivative
end
end CueTransport
