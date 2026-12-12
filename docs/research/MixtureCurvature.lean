import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Convex.Function
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
A scalar logit t mixes two fixed probabilities for the observed token.
The native probability p is strictly positive. The copy probability c may vanish.
All derivatives below hold p and c fixed, and all logarithms are natural.
-/
namespace MixtureCurvature
noncomputable section
open Finset

def gate (t : ℝ) := Real.exp t / (1 + Real.exp t)
def post (p c t : ℝ) := c * Real.exp t / (p + c * Real.exp t)
def prob (p c t : ℝ) := (1 - gate t) * p + gate t * c
def loss (p c t : ℝ) := - Real.log (prob p c t)
def score (p c t : ℝ) := gate t - post p c t
def bern (a : ℝ) := a * (1 - a)
def curvature (p c t : ℝ) := bern (gate t) - bern (post p c t)

variable {p c : ℝ}

theorem denom_pos (hp : 0 < p) (hc : 0 ≤ c) (t : ℝ) : 0 < p + c * Real.exp t :=
  add_pos_of_pos_of_nonneg hp (mul_nonneg hc (Real.exp_pos t).le)

theorem gate_denom (t : ℝ) : 0 < 1 + Real.exp t := add_pos one_pos (Real.exp_pos t)

theorem gate_range (t : ℝ) : 0 < gate t ∧ gate t < 1 :=
  ⟨div_pos (Real.exp_pos t) (gate_denom t),
    (div_lt_one (gate_denom t)).mpr (lt_add_of_pos_left _ one_pos)⟩

theorem post_range (hp : 0 < p) (hc : 0 ≤ c) (t : ℝ) :
    0 ≤ post p c t ∧ post p c t < 1 :=
  ⟨div_nonneg (mul_nonneg hc (Real.exp_pos t).le) (denom_pos hp hc t).le,
    (div_lt_one (denom_pos hp hc t)).mpr (lt_add_of_pos_left _ hp)⟩

theorem prob_formula (p c t : ℝ) :
    prob p c t = (p + c * Real.exp t) / (1 + Real.exp t) := by
  unfold prob gate
  field_simp [(gate_denom t).ne']
  ring

theorem prob_pos (hp : 0 < p) (hc : 0 ≤ c) (t : ℝ) : 0 < prob p c t := by
  rw [prob_formula]
  exact div_pos (denom_pos hp hc t) (gate_denom t)

theorem posterior (hp : 0 < p) (hc : 0 ≤ c) (t : ℝ) :
    post p c t = gate t * c / prob p c t := by
  rw [prob_formula, gate, post]
  field_simp [(gate_denom t).ne', (denom_pos hp hc t).ne']

theorem gap_score (hp : 0 < p) (hc : 0 ≤ c) (t : ℝ) :
    score p c t = bern (gate t) * (p-c) / prob p c t := by
  rw [score, posterior hp hc]
  have h := (prob_pos hp hc t).ne'
  field_simp
  unfold prob bern
  ring

theorem loss_decomposition (hp : 0 < p) (hc : 0 ≤ c) :
    loss p c = fun t => Real.log (1 + Real.exp t) - Real.log (p + c * Real.exp t) := by
  funext t
  rw [loss, prob_formula, Real.log_div (denom_pos hp hc t).ne' (gate_denom t).ne']
  ring

theorem positive_log {x : ℝ} (hx : 0 < x) : HasDerivAt Real.log x⁻¹ x := by
  have he : HasDerivAt Real.exp x (Real.log x) := by
    simpa only [Real.exp_log hx] using Real.hasDerivAt_exp (Real.log x)
  apply HasDerivAt.of_local_left_inverse (Real.continuousAt_log hx.ne') he hx.ne'
  exact (lt_mem_nhds hx).mono (fun _ h => Real.exp_log h)

theorem loss_gradient (hp : 0 < p) (hc : 0 ≤ c) (t : ℝ) :
    HasDerivAt (loss p c) (score p c t) t := by
  rw [loss_decomposition hp hc]
  have h := Real.hasDerivAt_exp t
  have ha := (positive_log (gate_denom t)).comp t (h.const_add 1)
  have hr := (positive_log (denom_pos hp hc t)).comp t ((h.const_mul c).const_add p)
  simpa only [Function.comp_def, score, gate, post, div_eq_mul_inv, mul_comm] using ha.fun_sub hr

theorem post_gradient (hp : 0 < p) (hc : 0 ≤ c) (t : ℝ) :
    HasDerivAt (post p c) (bern (post p c t)) t := by
  have h := (Real.hasDerivAt_exp t).const_mul c
  have hr := h.fun_div (h.const_add p) (denom_pos hp hc t).ne'
  convert hr using 1
  unfold bern post
  field_simp [(denom_pos hp hc t).ne']

theorem gate_gradient (t : ℝ) : HasDerivAt gate (bern (gate t)) t := by
  have h : gate = post 1 1 := by funext x; simp [gate, post]
  rw [h]
  exact post_gradient one_pos zero_le_one t

theorem score_gradient (hp : 0 < p) (hc : 0 ≤ c) (t : ℝ) :
    HasDerivAt (score p c) (curvature p c t) t :=
  (gate_gradient t).fun_sub (post_gradient hp hc t)

theorem second_derivative (hp : 0 < p) (hc : 0 ≤ c) (t : ℝ) :
    deriv (deriv (loss p c)) t = bern (gate t) - bern (post p c t) := by
  have h : deriv (loss p c) = score p c := funext fun u => (loss_gradient hp hc u).deriv
  rw [h]
  exact (score_gradient hp hc t).deriv

theorem sign_factor (p c t : ℝ) :
    curvature p c t = score p c t * (1 - gate t - post p c t) := by
  unfold curvature bern score
  ring

theorem fisher_residual (p c t : ℝ) :
    curvature p c t = score p c t ^ 2 + (1 - 2 * gate t) * score p c t := by
  unfold curvature bern score
  ring

theorem bern_bound (a : ℝ) : bern a ≤ 1/4 := by
  unfold bern
  nlinarith [sq_nonneg (a - 1/2)]

theorem curvature_bounds (hp : 0 < p) (hc : 0 ≤ c) (t : ℝ) :
    -(1/4) < curvature p c t ∧ curvature p c t ≤ 1/4 := by
  obtain ⟨h, h'⟩ := gate_range t
  obtain ⟨k, k'⟩ := post_range hp hc t
  have ha : 0 < bern (gate t) := mul_pos h (sub_pos.mpr h')
  have hr : 0 ≤ bern (post p c t) := mul_nonneg k (sub_nonneg.mpr k'.le)
  unfold curvature
  constructor
  · linarith [bern_bound (post p c t)]
  · linarith [bern_bound (gate t)]

theorem upper_attained : curvature 1 0 0 = 1/4 := by
  norm_num [curvature, bern, gate, post]

theorem lower_approached {ε : ℝ} (hε : 0 < ε) (h1 : ε ≤ 1) :
    0 < ε ∧ ε ≤ 1 ∧ curvature 1 ε (- Real.log ε) < -(1/4) + ε := by
  have e : post 1 ε (- Real.log ε) = 1/2 := by
    rw [post, Real.exp_neg, Real.exp_log hε, mul_inv_cancel₀ hε.ne']
    norm_num
  have a : gate (- Real.log ε) = 1 / (1 + ε) := by
    rw [gate, Real.exp_neg, Real.exp_log hε]
    have h : 0 < 1 + ε⁻¹ := add_pos one_pos (inv_pos.mpr hε)
    field_simp
    ring
  refine ⟨hε, h1, ?_⟩
  rw [curvature, e, a, bern, bern]
  have k : 0 < 1 + ε := add_pos one_pos hε
  have j : 1 < (1 + ε)^2 := by nlinarith [sq_nonneg ε]
  have bound : ε / (1 + ε)^2 < ε := div_lt_self hε j
  have eq : 1 / (1 + ε) * (1 - 1 / (1 + ε)) = ε / (1 + ε)^2 := by
    field_simp
    ring
  rw [eq]
  linarith

theorem negative_example : curvature 1 (1/4) (Real.log 4) = -(9/100) := by
  norm_num [curvature, bern, gate, post, Real.exp_log (show (0:ℝ) < 4 by norm_num)]

/-- A direct midpoint violation, holding both token probabilities fixed. -/
theorem nonconvex : ¬ ConvexOn ℝ Set.univ (loss 1 (1/4)) := by
  intro h
  have mid := h.2 (Set.mem_univ (Real.log 2)) (Set.mem_univ (Real.log 8))
    (show (0:ℝ) ≤ 1/2 by norm_num) (show (0:ℝ) ≤ 1/2 by norm_num) (by norm_num)
  simp only [smul_eq_mul] at mid
  have e : (1:ℝ)/2 * Real.log 2 + 1/2 * Real.log 8 = Real.log 4 := by
    have m := Real.log_mul (show (2:ℝ) ≠ 0 by norm_num) (show (8:ℝ) ≠ 0 by norm_num)
    have n := Real.log_mul (show (4:ℝ) ≠ 0 by norm_num) (show (4:ℝ) ≠ 0 by norm_num)
    norm_num at m n
    linarith
  rw [e] at mid
  have e2 : prob 1 (1/4) (Real.log 2) = 1/2 := by
    norm_num [prob_formula, Real.exp_log (show (0:ℝ) < 2 by norm_num)]
  have e4 : prob 1 (1/4) (Real.log 4) = 2/5 := by
    norm_num [prob_formula, Real.exp_log (show (0:ℝ) < 4 by norm_num)]
  have e8 : prob 1 (1/4) (Real.log 8) = 1/3 := by
    norm_num [prob_formula, Real.exp_log (show (0:ℝ) < 8 by norm_num)]
  simp only [loss, e2, e4, e8] at mid
  have strict := Real.log_lt_log (show (0:ℝ) < 2/5 * (2/5) by norm_num)
    (show (2:ℝ)/5 * (2/5) < 1/2 * (1/3) by norm_num)
  rw [Real.log_mul (by norm_num) (by norm_num), Real.log_mul (by norm_num) (by norm_num)] at strict
  linarith


theorem gate_injective : Function.Injective gate := by
  intro t u h
  unfold gate at h
  have k := (div_eq_div_iff (gate_denom t).ne' (gate_denom u).ne').mp h
  exact Real.exp_injective (by linarith only [k])

theorem informative_score (hp : 0 < p) (hc : 0 ≤ c) (h : p ≠ c) (t : ℝ) :
    score p c t ≠ 0 := by
  rw [gap_score hp hc]
  have ha := gate_range t
  have b : 0 < bern (gate t) := mul_pos ha.1 (sub_pos.mpr ha.2)
  exact div_ne_zero (mul_ne_zero b.ne' (sub_ne_zero.mpr h)) (prob_pos hp hc t).ne'

/-- The supporting line in mixture-probability coordinates has a finite
    slope even though the logit's sigmoid can saturate. -/
theorem tangent_identity (hp : 0 < p) (hc : 0 ≤ c) (t u : ℝ) :
    (gate u - gate t) / bern (gate t) * score p c t =
      1 - prob p c u / prob p c t := by
  rw [gap_score hp hc]
  have ha := gate_range t
  have b : 0 < bern (gate t) := mul_pos ha.1 (sub_pos.mpr ha.2)
  have hm := prob_pos hp hc t
  field_simp
  unfold prob
  ring

theorem tangent (hp : 0 < p) (hc : 0 ≤ c) (t u : ℝ) :
    (gate u - gate t) / bern (gate t) * score p c t ≤ loss p c u - loss p c t := by
  rw [tangent_identity hp hc]
  have ht := prob_pos hp hc t
  have hu := prob_pos hp hc u
  have h := Real.log_le_sub_one_of_pos (div_pos hu ht)
  rw [Real.log_div hu.ne' ht.ne'] at h
  unfold loss
  linarith

theorem tangent_strict (hp : 0 < p) (hc : 0 ≤ c) (h : p ≠ c) {t u : ℝ} (hne : t ≠ u) :
    (gate u - gate t) / bern (gate t) * score p c t < loss p c u - loss p c t := by
  rw [tangent_identity hp hc]
  have ht := prob_pos hp hc t
  have hu := prob_pos hp hc u
  have neq : prob p c u / prob p c t ≠ 1 := by
    intro e
    have eq := (div_eq_one_iff_eq ht.ne').mp e
    unfold prob at eq
    have k : (gate t - gate u) * (p-c) = 0 := by linarith only [eq]
    exact hne (gate_injective (sub_eq_zero.mp ((mul_eq_zero.mp k).resolve_right
      (sub_ne_zero.mpr h))))
  have k := Real.log_lt_sub_one_of_pos (div_pos hu ht) neq
  rw [Real.log_div hu.ne' ht.ne'] at k
  unfold loss
  linarith

section Finite
variable {I : Type*} [Fintype I]
variable {P C W : I → ℝ} {t : ℝ}

def total (W P C : I → ℝ) (t : ℝ) := ∑ i, W i * loss (P i) (C i) t
def gradient (W P C : I → ℝ) (t : ℝ) := ∑ i, W i * score (P i) (C i) t
def hessian (W P C : I → ℝ) (t : ℝ) := ∑ i, W i * curvature (P i) (C i) t
def squares (W P C : I → ℝ) (t : ℝ) := ∑ i, W i * score (P i) (C i) t ^ 2

theorem total_gradient (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i) (W : I → ℝ) (t : ℝ) :
    HasDerivAt (total W P C) (gradient W P C t) t := by
  apply HasDerivAt.fun_sum (A := fun i u => W i * loss (P i) (C i) u)
  exact fun i _ => (loss_gradient (hp i) (hc i) t).const_mul (W i)

theorem total_hessian (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i) (W : I → ℝ) (t : ℝ) :
    HasDerivAt (gradient W P C) (hessian W P C t) t := by
  apply HasDerivAt.fun_sum (A := fun i u => W i * score (P i) (C i) u)
  exact fun i _ => (score_gradient (hp i) (hc i) t).const_mul (W i)

theorem weighted_fisher_residual (W P C : I → ℝ) (t : ℝ) :
    hessian W P C t = squares W P C t + (1 - 2 * gate t) * gradient W P C t := by
  unfold hessian squares gradient
  rw [mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by rw [fisher_residual]; ring

theorem stationary_curvature (hw : ∀ i, 0 ≤ W i)
    (h : gradient W P C t = 0) : hessian W P C t = squares W P C t ∧ 0 ≤ hessian W P C t := by
  rw [weighted_fisher_residual, h, mul_zero, add_zero]
  exact ⟨rfl, sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)⟩

theorem stationary_positive (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i)
    (hw : ∀ i, 0 ≤ W i) (ident : ∃ i, 0 < W i ∧ P i ≠ C i) (h : gradient W P C t = 0) :
    0 < hessian W P C t := by
  rw [(stationary_curvature hw h).1]
  obtain ⟨i, wi, diff⟩ := ident
  exact lt_of_lt_of_le
    (mul_pos wi (sq_pos_of_ne_zero (informative_score (hp i) (hc i) diff t)))
    (single_le_sum (s := univ) (f := fun j => W j * score (P j) (C j) t ^ 2)
      (fun j _ => mul_nonneg (hw j) (sq_nonneg _)) (mem_univ i))

theorem global_bound (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i)
    (hw : ∀ i, 0 ≤ W i) (t u : ℝ) :
    (gate u - gate t) / bern (gate t) * gradient W P C t ≤ total W P C u - total W P C t := by
  unfold total gradient
  rw [mul_sum, ← sum_sub_distrib]
  apply sum_le_sum
  intro i _
  rw [mul_left_comm, ← mul_sub]
  exact mul_le_mul_of_nonneg_left (tangent (hp i) (hc i) t u) (hw i)

theorem stationary_global (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i)
    (hw : ∀ i, 0 ≤ W i) (h : gradient W P C t = 0) (u : ℝ) :
    total W P C t ≤ total W P C u := by
  have k := global_bound hp hc hw t u
  rw [h, mul_zero] at k
  exact sub_nonneg.mp k

theorem stationary_unique (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i)
    (hw : ∀ i, 0 ≤ W i) (ident : ∃ i, 0 < W i ∧ P i ≠ C i)
    (h : gradient W P C t = 0) {u : ℝ} (hne : t ≠ u) :
    total W P C t < total W P C u := by
  suffices k : (gate u - gate t) / bern (gate t) * gradient W P C t <
      total W P C u - total W P C t by
    rw [h, mul_zero] at k
    exact sub_pos.mp k
  unfold total gradient
  rw [mul_sum, ← sum_sub_distrib]
  apply sum_lt_sum
  · intro i _
    rw [mul_left_comm, ← mul_sub]
    exact mul_le_mul_of_nonneg_left (tangent (hp i) (hc i) t u) (hw i)
  · obtain ⟨i, wi, diff⟩ := ident
    refine ⟨i, mem_univ i, ?_⟩
    rw [mul_left_comm, ← mul_sub]
    exact mul_lt_mul_of_pos_left (tangent_strict (hp i) (hc i) diff hne) wi

/-- Draw each outcome from the fixed mixture at t. These weights remain fixed
    when differentiating at t. -/
def model (P C : I → ℝ) (t : ℝ) (i : I) := prob (P i) (C i) t
def overlap (P C : I → ℝ) (t : ℝ) := ∑ i, P i * C i / prob (P i) (C i) t
def update (W P C : I → ℝ) (u : ℝ) := ∑ i, W i * post (P i) (C i) u
def logit (a : ℝ) := Real.log a - Real.log (1-a)

theorem model_mass (hp1 : (∑ i, P i) = 1) (hc1 : (∑ i, C i) = 1) (t : ℝ) :
    (∑ i, model P C t i) = 1 := by
  unfold model prob
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, hp1, hc1]
  ring

theorem update_identity (hw : (∑ i, W i) = 1) (P C : I → ℝ) (t : ℝ) :
    update W P C t = gate t - gradient W P C t := by
  simp only [gradient, score, mul_sub, sum_sub_distrib, ← sum_mul, hw, one_mul, sub_sub_cancel,
    update]

theorem model_stationary (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i)
    (hp1 : (∑ i, P i) = 1) (hc1 : (∑ i, C i) = 1) (t : ℝ) :
    gradient (model P C t) P C t = 0 := by
  have h : update (model P C t) P C t = gate t := by
    unfold update model
    calc
      _ = ∑ i, gate t * C i := by
        apply sum_congr rfl
        intro i _
        rw [posterior (hp i) (hc i), mul_div_cancel₀ _ (prob_pos (hp i) (hc i) t).ne']
      _ = _ := by rw [← mul_sum, hc1, mul_one]
  rw [update_identity (model_mass hp1 hc1 t)] at h
  linarith

theorem posterior_variance (hp : 0 < p) (hc : 0 ≤ c) (t : ℝ) :
    prob p c t * bern (post p c t) = bern (gate t) * (p*c / prob p c t) := by
  rw [bern, posterior hp hc]
  have h := prob_pos hp hc t
  field_simp
  unfold prob bern
  ring

/-- Fisher information is the complete-data information times one minus overlap. -/
theorem fisher_overlap (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i)
    (hp1 : (∑ i, P i) = 1) (hc1 : (∑ i, C i) = 1) (t : ℝ) :
    squares (model P C t) P C t = bern (gate t) * (1 - overlap P C t) := by
  have h := model_stationary hp hc hp1 hc1 t
  have hw : ∀ i, 0 ≤ model P C t i := fun i => (prob_pos (hp i) (hc i) t).le
  rw [← (stationary_curvature hw h).1]
  unfold hessian curvature
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, model_mass hp1 hc1, one_mul, mul_one]
  unfold overlap
  rw [mul_sum]
  congr 1
  exact sum_congr rfl fun i _ => posterior_variance (hp i) (hc i) t

theorem fisher_distance (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i) (t : ℝ) :
    squares (model P C t) P C t =
      bern (gate t)^2 * ∑ i, (P i - C i)^2 / prob (P i) (C i) t := by
  unfold squares model
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  rw [gap_score (hp i) (hc i)]
  have h := prob_pos (hp i) (hc i) t
  field_simp

theorem overlap_pos (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i)
    (hc1 : (∑ i, C i) = 1) (t : ℝ) : 0 < overlap P C t := by
  have pos : ∃ i, 0 < C i := by
    by_contra! h
    have k : (∑ i, C i) ≤ 0 := sum_nonpos fun i _ => h i
    linarith
  obtain ⟨i, hi⟩ := pos
  apply lt_of_lt_of_le (div_pos (mul_pos (hp i) hi) (prob_pos (hp i) (hc i) t))
  exact single_le_sum (s := univ) (f := fun j => P j * C j / prob (P j) (C j) t)
    (fun j _ => div_nonneg (mul_nonneg (hp j).le (hc j)) (prob_pos (hp j) (hc j) t).le)
    (mem_univ i)

theorem fisher_strict (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i)
    (hp1 : (∑ i, P i) = 1) (hc1 : (∑ i, C i) = 1) (different : P ≠ C) (t : ℝ) :
    0 < squares (model P C t) P C t ∧ squares (model P C t) P C t < bern (gate t) := by
  have g := gate_range t
  have b : 0 < bern (gate t) := mul_pos g.1 (sub_pos.mpr g.2)
  have ident : ∃ i, 0 < model P C t i ∧ P i ≠ C i := by
    by_contra! e
    exact different (funext fun i => e i (prob_pos (hp i) (hc i) t))
  have h := model_stationary hp hc hp1 hc1 t
  have hw : ∀ i, 0 ≤ model P C t i := fun i => (prob_pos (hp i) (hc i) t).le
  constructor
  · rw [← (stationary_curvature hw h).1]
    exact stationary_positive hp hc hw ident h
  · rw [fisher_overlap hp hc hp1 hc1]
    exact mul_lt_of_lt_one_right b (sub_lt_self _ (overlap_pos hp hc hc1 t))

theorem logit_gradient {a : ℝ} (ha : 0 < a) (h1 : a < 1) :
    HasDerivAt logit (bern a)⁻¹ a := by
  have he : HasDerivAt (fun x : ℝ => 1-x) (-1) a := (hasDerivAt_id' a).const_sub 1
  have h := (positive_log ha).fun_sub ((positive_log (sub_pos.mpr h1)).comp a he)
  have k : (bern a)⁻¹ = a⁻¹ - (1-a)⁻¹ * (-1) := by
    unfold bern
    have b := sub_pos.mpr h1
    field_simp
    ring
  rw [k]
  exact h

theorem logit_gate (t : ℝ) : logit (gate t) = t := by
  have g := gate_range t
  rw [logit, ← Real.log_div g.1.ne' (sub_pos.mpr g.2).ne']
  have k : gate t / (1 - gate t) = Real.exp t := by
    rw [div_eq_iff (sub_pos.mpr g.2).ne']
    unfold gate
    field_simp [(gate_denom t).ne']
    ring
  exact k ▸ Real.log_exp t

/-- One EM step in logit coordinates, with the observation weights held fixed. -/
def em (W P C : I → ℝ) (u : ℝ) := logit (update W P C u)

theorem em_fixed_deriv (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i)
    (hw : (∑ i, W i) = 1) (h : gradient W P C t = 0) :
    em W P C t = t ∧ HasDerivAt (em W P C) (1 - squares W P C t / bern (gate t)) t := by
  have e : update W P C t = gate t := by rw [update_identity hw, h, sub_zero]
  refine ⟨by rw [em, e, logit_gate], ?_⟩
  have d : HasDerivAt (update W P C) (bern (gate t) - hessian W P C t) t := by
    rw [show update W P C = fun u => gate u - gradient W P C u from funext
      (fun u => update_identity hw P C u)]
    exact (gate_gradient t).fun_sub (total_hessian hp hc W t)
  have g := gate_range t
  have a : 0 < update W P C t := e.symm ▸ g.1
  have b : update W P C t < 1 := e.symm ▸ g.2
  have deriv := (logit_gradient a b).comp t d
  rw [e, weighted_fisher_residual, h, mul_zero, add_zero] at deriv
  have pos : 0 < bern (gate t) := mul_pos g.1 (sub_pos.mpr g.2)
  rw [show 1 - squares W P C t / bern (gate t) =
      (bern (gate t))⁻¹ * (bern (gate t) - squares W P C t) by
    field_simp]
  exact deriv

theorem population_em (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i)
    (hp1 : (∑ i, P i) = 1) (hc1 : (∑ i, C i) = 1) (different : P ≠ C) (t : ℝ) :
    em (model P C t) P C t = t ∧
      HasDerivAt (em (model P C t) P C) (overlap P C t) t ∧
      0 < overlap P C t ∧ overlap P C t < 1 := by
  obtain ⟨he, hd⟩ := em_fixed_deriv hp hc (model_mass hp1 hc1 t)
    (model_stationary hp hc hp1 hc1 t)
  have g := gate_range t
  have pos : 0 < bern (gate t) := mul_pos g.1 (sub_pos.mpr g.2)
  rw [fisher_overlap hp hc hp1 hc1 t, mul_div_cancel_left₀ _ pos.ne', sub_sub_cancel] at hd
  refine ⟨he, hd, overlap_pos hp hc hc1 t, ?_⟩
  have k := (fisher_strict hp hc hp1 hc1 different t).1
  rw [fisher_overlap hp hc hp1 hc1 t] at k
  exact sub_pos.mp (pos_of_mul_pos_right k pos.le)

/-- At an informative empirical stationary point, the rate is a posterior-variance
    ratio. No assumption that the outcome law equals a mixture is needed. -/
theorem empirical_em_rate (hp : ∀ i, 0 < P i) (hc : ∀ i, 0 ≤ C i)
    (hw : ∀ i, 0 ≤ W i) (hw1 : (∑ i, W i) = 1)
    (ident : ∃ i, 0 < W i ∧ P i ≠ C i) (h : gradient W P C t = 0) :
    let rate := (∑ i, W i * bern (post (P i) (C i) t)) / bern (gate t)
    em W P C t = t ∧ HasDerivAt (em W P C) rate t ∧ 0 < rate ∧ rate < 1 := by
  let v := fun i => W i * bern (post (P i) (C i) t)
  have b : 0 < bern (gate t) := mul_pos (gate_range t).1 (sub_pos.mpr (gate_range t).2)
  have split : hessian W P C t = bern (gate t) - ∑ i, v i := by
    simp only [hessian, curvature, mul_sub, sum_sub_distrib, ← sum_mul, hw1, one_mul, v]
  have k := stationary_positive hp hc hw ident h
  rw [split] at k
  have mass : 0 < ∑ i, W i * post (P i) (C i) t := by
    change 0 < update W P C t
    rw [update_identity hw1, h, sub_zero]
    exact (gate_range t).1
  have pos : ∃ i, 0 < W i * post (P i) (C i) t := by
    by_contra! e
    exact mass.not_ge (sum_nonpos fun i _ => e i)
  obtain ⟨i, hi⟩ := pos
  have vpos : 0 < ∑ j, v j := by
    have vi : 0 < v i := by
      unfold v bern
      rw [← mul_assoc]
      exact mul_pos hi (sub_pos.mpr (post_range (hp i) (hc i) t).2)
    apply lt_of_lt_of_le vi
    apply single_le_sum (f := v) _ (mem_univ i)
    intro j _
    have a := post_range (hp j) (hc j) t
    exact mul_nonneg (hw j) (mul_nonneg a.1 (sub_nonneg.mpr a.2.le))
  obtain ⟨fix, d⟩ := em_fixed_deriv hp hc hw1 h
  rw [← (stationary_curvature hw h).1, split, sub_div, div_self b.ne', sub_sub_cancel] at d
  exact ⟨fix, d, div_pos vpos b, (div_lt_one b).mpr (sub_pos.mp k)⟩

end Finite
#print axioms denom_pos
#print axioms gate_denom
#print axioms gate_range
#print axioms post_range
#print axioms prob_formula
#print axioms prob_pos
#print axioms posterior
#print axioms gap_score
#print axioms loss_decomposition
#print axioms positive_log
#print axioms loss_gradient
#print axioms post_gradient
#print axioms gate_gradient
#print axioms score_gradient
#print axioms second_derivative
#print axioms sign_factor
#print axioms fisher_residual
#print axioms bern_bound
#print axioms curvature_bounds
#print axioms upper_attained
#print axioms lower_approached
#print axioms negative_example
#print axioms nonconvex
#print axioms gate_injective
#print axioms informative_score
#print axioms tangent_identity
#print axioms tangent
#print axioms tangent_strict
#print axioms total_gradient
#print axioms total_hessian
#print axioms weighted_fisher_residual
#print axioms stationary_curvature
#print axioms stationary_positive
#print axioms global_bound
#print axioms stationary_global
#print axioms stationary_unique
#print axioms model_mass
#print axioms update_identity
#print axioms model_stationary
#print axioms posterior_variance
#print axioms fisher_overlap
#print axioms fisher_distance
#print axioms overlap_pos
#print axioms fisher_strict
#print axioms logit_gradient
#print axioms logit_gate
#print axioms em_fixed_deriv
#print axioms population_em
#print axioms empirical_em_rate
end
end MixtureCurvature
