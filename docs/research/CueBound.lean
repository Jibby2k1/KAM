import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
One coarse observation is fixed throughout. The cue and outcome have a finite
joint law, possibly with zero cells. Both marginals are positive on the chosen
alphabets. All forecasts use the same two positive endpoints.
-/
namespace CueBound
open Finset Filter Topology
noncomputable section

variable {D Y : Type*} [Fintype D] [Fintype Y]

def cue (u : D → Y → ℝ) (d : D) := ∑ y, u d y
def token (u : D → Y → ℝ) (y : Y) := ∑ d, u d y
def base (u : D → Y → ℝ) (d : D) (y : Y) := cue u d * token u y

structure Joint (u : D → Y → ℝ) : Prop where
  nonneg : ∀ d y, 0 ≤ u d y
  mass : ∑ d, ∑ y, u d y = 1
  cue_pos : ∀ d, 0 < cue u d
  token_pos : ∀ y, 0 < token u y

structure Law (p : Y → ℝ) : Prop where
  pos : ∀ y, 0 < p y
  mass : ∑ y, p y = 1

def info (u : D → Y → ℝ) :=
  ∑ d, ∑ y, u d y * Real.log (u d y / base u d y)

def gain (u : D → Y → ℝ) (q : Y → ℝ) (f : D → Y → ℝ) :=
  ∑ d, ∑ y, u d y * Real.log (f d y / q y)

def cross (u : D → Y → ℝ) (q : Y → ℝ) (f : D → Y → ℝ) :=
  ∑ d, ∑ y, base u d y * (f d y / q y)

def segment (L U : Y → ℝ) (a : ℝ) (y : Y) := (1-a) * L y + a * U y
def inside (a : ℝ) : Prop := 0 ≤ a ∧ a ≤ 1
def score (p q : Y → ℝ) := ∑ y, p y * Real.log (q y)
def slopeTo (p q r : Y → ℝ) := (∑ y, p y * (r y / q y)) - 1
def excess (p q L U : Y → ℝ) := max (slopeTo p q L) (slopeTo p q U)

variable {u : D → Y → ℝ} {p q L U : Y → ℝ} {f : D → Y → ℝ}
variable {a : ℝ} {s : D → ℝ}

theorem token_law (h : Joint u) : Law (token u) := by
  refine ⟨h.token_pos, ?_⟩
  unfold token
  rw [sum_comm, h.mass]

theorem segment_law (hl : Law L) (hu : Law U) (ha : inside a) :
    Law (segment L U a) := by
  constructor
  · intro y
    rcases ha.1.eq_or_lt with e | h
    · simpa [segment, ← e] using hl.pos y
    exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr ha.2) (hl.pos y).le)
      (mul_pos h (hu.pos y))
  · unfold segment
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, hl.mass, hu.mass]
    ring

/-- Tangency of the logarithm, including cells of zero joint mass. -/
theorem cell (v b r : ℝ) (hv : 0 ≤ v) (hb : 0 < b) (hr : 0 < r) :
    v * Real.log r ≤ v * Real.log (v / b) + (b * r - v) := by
  rcases hv.eq_or_lt with hz | hv
  · rw [← hz, zero_mul, zero_mul, sub_zero, zero_add]
    exact (mul_pos hb hr).le
  have h := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos hr (div_pos hv hb))) hv.le
  rw [Real.log_div hr.ne' (div_pos hv hb).ne', mul_sub, mul_sub,
      mul_one, div_div_eq_mul_div, mul_div_cancel₀ _ hv.ne'] at h
  linarith

theorem gain_cross (h : Joint u) (hq : Law q) (hf : ∀ d, Law (f d)) :
    gain u q f ≤ info u + (cross u q f - 1) := by
  have bound := sum_le_sum (s := univ) (fun d _ => sum_le_sum (s := univ)
    (fun y _ => cell (u d y) (base u d y) (f d y / q y) (h.nonneg d y)
      (mul_pos (h.cue_pos d) (h.token_pos y)) (div_pos ((hf d).pos y) (hq.pos y))))
  simp only [sum_add_distrib, sum_sub_distrib, h.mass] at bound
  exact bound

theorem slope_affine (p q L U : Y → ℝ) (a : ℝ) :
    slopeTo p q (segment L U a) = (1-a)*slopeTo p q L + a*slopeTo p q U := by
  have eq (y : Y) : p y * (segment L U a y / q y) =
      (1-a) * (p y * (L y / q y)) + a * (p y * (U y / q y)) := by
    unfold segment
    ring
  unfold slopeTo
  simp only [eq, sum_add_distrib, ← mul_sum]
  ring

theorem endpoint_bound {e : ℝ} (left : slopeTo p q L ≤ e) (right : slopeTo p q U ≤ e)
    (ha : inside a) : slopeTo p q (segment L U a) ≤ e := by
  rw [slope_affine]
  have hl := mul_le_mul_of_nonneg_left left (sub_nonneg.mpr ha.2)
  have hu := mul_le_mul_of_nonneg_left right ha.1
  linarith

theorem price {e : ℝ} (h : Joint u)
    (left : slopeTo (token u) q L ≤ e) (right : slopeTo (token u) q U ≤ e)
    (hs : ∀ d, inside (s d)) :
    cross u q (fun d => segment L U (s d)) ≤ 1 + e := by
  unfold cross
  calc
    _ ≤ ∑ d, cue u d * (1 + e) := by
      apply sum_le_sum
      intro d _
      have he := endpoint_bound left right (hs d)
      unfold slopeTo at he
      rw [mul_add, mul_one]
      simp only [base, mul_assoc, ← mul_sum]
      linarith [mul_le_mul_of_nonneg_left he (h.cue_pos d).le]
    _ = _ := by rw [← sum_mul, show ∑ d, cue u d = 1 from h.mass, one_mul]

theorem gain_endpoints (h : Joint u) (hq : Law q) (hl : Law L) (hu : Law U)
    (hs : ∀ d, inside (s d)) :
    gain u q (fun d => segment L U (s d)) ≤ info u + excess (token u) q L U := by
  have he := price (q := q) (L := L) (U := U) h (le_max_left _ _) (le_max_right _ _) hs
  have hb := gain_cross (f := fun d => segment L U (s d)) h hq
    (fun d => segment_law hl hu (hs d))
  unfold excess
  linarith

theorem positive_log {x : ℝ} (hx : 0 < x) : HasDerivAt Real.log x⁻¹ x := by
  have he : HasDerivAt Real.exp x (Real.log x) := by
    simpa only [Real.exp_log hx] using Real.hasDerivAt_exp (Real.log x)
  apply HasDerivAt.of_local_left_inverse (Real.continuousAt_log hx.ne') he hx.ne'
  exact (lt_mem_nhds hx).mono (fun _ h => Real.exp_log h)

theorem directional (hp : Law p) (hq : Law q) (r : Y → ℝ) :
    HasDerivAt (fun t => score p (segment q r t)) (slopeTo p q r) 0 := by
  have val : slopeTo p q r = ∑ y, p y * (q y)⁻¹ * (r y - q y) := by
    have eq (y : Y) : p y * (q y)⁻¹ * (r y - q y) = p y * (r y / q y) - p y := by
      rw [mul_sub, mul_assoc (p y) _ (q y), inv_mul_cancel₀ (hq.pos y).ne', mul_one]
      ring
    simp only [eq, sum_sub_distrib, hp.mass, slopeTo]
  rw [val]
  apply HasDerivAt.fun_sum (A := fun y t => p y * Real.log (segment q r t y))
  intro y _
  have line : HasDerivAt (fun t => segment q r t y) (r y - q y) 0 := by
    have k := hasDerivAt_id' (0:ℝ)
    convert ((k.const_sub 1).mul_const (q y)).fun_add (k.mul_const (r y)) using 1
    ring
  have hlog : HasDerivAt Real.log (q y)⁻¹ (segment q r 0 y) := by
    simpa [segment] using positive_log (hq.pos y)
  simpa only [Function.comp_def, mul_assoc] using ((hlog.comp 0 line).const_mul (p y))

theorem right_max {g : ℝ → ℝ} {z : ℝ} (hg : HasDerivAt g z 0)
    (top : ∀ t, inside t → g t ≤ g 0) : z ≤ 0 := by
  apply le_of_tendsto hg.tendsto_slope_zero_right
  filter_upwards [Ioo_mem_nhdsGT (zero_lt_one : (0:ℝ) < 1)] with t ht
  rw [zero_add, smul_eq_mul]
  exact mul_nonpos_of_nonneg_of_nonpos (inv_nonneg.mpr ht.1.le)
    (sub_nonpos.mpr (top t ⟨ht.1.le, ht.2.le⟩))

omit [Fintype Y] in
/-- A path from one feasible forecast to another stays in the same segment. -/
theorem along {b t : ℝ} (ha : inside a) (hb : inside b) (ht : inside t) :
    inside ((1-t)*a + t*b) ∧
      segment (segment L U a) (segment L U b) t = segment L U ((1-t)*a + t*b) := by
  constructor
  · have hp := sub_nonneg.mpr ht.2
    refine ⟨add_nonneg (mul_nonneg hp ha.1) (mul_nonneg ht.1 hb.1), ?_⟩
    linarith [mul_le_mul_of_nonneg_left ha.2 hp, mul_le_mul_of_nonneg_left hb.2 ht.1]
  · funext y
    unfold segment
    ring

def Best (p L U : Y → ℝ) (a : ℝ) : Prop :=
  ∀ b, inside b → score p (segment L U b) ≤ score p (segment L U a)

theorem optimal_sign (hp : Law p) (hl : Law L) (hu : Law U) (ha : inside a)
    (best : Best p L U a) {b : ℝ} (hb : inside b) :
    slopeTo p (segment L U a) (segment L U b) ≤ 0 := by
  apply right_max (directional hp (segment_law hl hu ha) _)
  intro t ht
  obtain ⟨hf, he⟩ := along (L := L) (U := U) ha hb ht
  rw [he, show segment (segment L U a) (segment L U b) 0 = segment L U a by
    funext i; simp [segment]]
  exact best _ hf

theorem self_slope (hp : Law p) (hq : Law q) : slopeTo p q q = 0 := by
  simp only [slopeTo, div_self (hq.pos _).ne', mul_one, hp.mass, sub_self]

theorem excess_nonneg (hp : Law p) (hl : Law L) (hu : Law U) (ha : inside a) :
    0 ≤ excess p (segment L U a) L U := by
  have hc := endpoint_bound (p := p) (q := segment L U a) (L := L) (U := U)
    (le_max_left _ _) (le_max_right _ _) ha
  rw [self_slope hp (segment_law hl hu ha)] at hc
  exact hc

theorem optimal_excess (hp : Law p) (hl : Law L) (hu : Law U) (ha : inside a)
    (best : Best p L U a) : excess p (segment L U a) L U = 0 := by
  apply le_antisymm _ (excess_nonneg hp hl hu ha)
  apply max_le
  · simpa [show segment L U 0 = L by funext i; simp [segment]] using
      optimal_sign hp hl hu ha best (b := 0) ⟨le_rfl,zero_le_one⟩
  · simpa [show segment L U 1 = U by funext i; simp [segment]] using
      optimal_sign hp hl hu ha best (b := 1) ⟨zero_le_one,le_rfl⟩

theorem score_slope {r : Y → ℝ} (hp : Law p) (hq : Law q) (hr : Law r) :
    score p r - score p q ≤ slopeTo p q r := by
  have bound := sum_le_sum (s := univ) (fun y _ => mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos (hr.pos y) (hq.pos y))) (hp.pos y).le)
  simp only [Real.log_div (hr.pos _).ne' (hq.pos _).ne', mul_sub, mul_one,
    sum_sub_distrib, hp.mass] at bound
  exact bound

/-- The endpoint certificate is exact for stationarity on the segment. -/
theorem zero_iff_best (hp : Law p) (hl : Law L) (hu : Law U) (ha : inside a) :
    excess p (segment L U a) L U = 0 ↔ Best p L U a := by
  refine ⟨?_, optimal_excess hp hl hu ha⟩
  intro e b hb
  have slope := endpoint_bound (p := p) (q := segment L U a) (L := L) (U := U)
    (le_max_left _ _) (le_max_right _ _) hb
  apply sub_nonpos.mp
  exact (score_slope hp (segment_law hl hu ha) (segment_law hl hu hb)).trans
    (slope.trans_eq e)

theorem gain_optimal (h : Joint u) (hl : Law L) (hu : Law U) (ha : inside a)
    (best : Best (token u) L U a) (hs : ∀ d, inside (s d)) :
    gain u (segment L U a) (fun d => segment L U (s d)) ≤ info u := by
  have bound := gain_endpoints h (segment_law hl hu ha) hl hu hs
  rw [optimal_excess (token_law h) hl hu ha best, add_zero] at bound
  exact bound

/-- Rescale the likelihood ratio by any positive cap on its cross moment. -/
theorem gain_log_price {z : ℝ} (h : Joint u) (hq : Law q) (hf : ∀ d, Law (f d))
    (hz : 0 < z) (cap : cross u q f ≤ z) : gain u q f ≤ info u + Real.log z := by
  have aux (d : D) (y : Y) :
      u d y * Real.log (f d y / q y) - u d y * Real.log z ≤
      u d y * Real.log (u d y / base u d y) + (base u d y * (f d y / q y) * z⁻¹ - u d y) := by
    have pos := div_pos ((hf d).pos y) (hq.pos y)
    have t := cell (u d y) (base u d y) ((f d y / q y) / z) (h.nonneg d y)
      (mul_pos (h.cue_pos d) (h.token_pos y)) (div_pos pos hz)
    rw [Real.log_div pos.ne' hz.ne', mul_sub, ← mul_div_assoc, div_eq_mul_inv _ z] at t
    exact t
  have bound := sum_le_sum (s := univ) (fun d _ => sum_le_sum (s := univ)
    (fun y _ => aux d y))
  simp only [sum_add_distrib, sum_sub_distrib, ← sum_mul, h.mass, one_mul] at bound
  have unit := (div_le_one hz).mpr cap
  unfold gain info
  rw [div_eq_mul_inv] at unit
  unfold cross at unit
  linarith

theorem gain_log_endpoints (h : Joint u) (hl : Law L) (hu : Law U) (ha : inside a)
    (hs : ∀ d, inside (s d)) :
    gain u (segment L U a) (fun d => segment L U (s d)) ≤
      info u + Real.log (1 + excess (token u) (segment L U a) L U) := by
  exact gain_log_price h (segment_law hl hu ha) (fun d => segment_law hl hu (hs d))
    (add_pos_of_pos_of_nonneg one_pos (excess_nonneg (token_law h) hl hu ha))
    (price h (le_max_left _ _) (le_max_right _ _) hs)

#print axioms token_law
#print axioms segment_law
#print axioms cell
#print axioms gain_cross
#print axioms slope_affine
#print axioms endpoint_bound
#print axioms price
#print axioms gain_endpoints
#print axioms positive_log
#print axioms directional
#print axioms right_max
#print axioms along
#print axioms optimal_sign
#print axioms self_slope
#print axioms excess_nonneg
#print axioms optimal_excess
#print axioms score_slope
#print axioms zero_iff_best
#print axioms gain_optimal
#print axioms gain_log_price
#print axioms gain_log_endpoints
end
end CueBound
