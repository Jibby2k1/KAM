import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A diagnostic for a native conditional forecast p and a proposed correction q.
The outcome law r is distinct from either forecast. Use a common finite support
with p and q strictly positive. All logarithms are natural.
-/
namespace EntropyGap
noncomputable section
open Finset

variable {ι : Type*} [Fintype ι]

def Law (p : ι → ℝ) : Prop := (∀ i, 0 < p i) ∧ ∑ i, p i = 1
def entropy (p : ι → ℝ) : ℝ := -(∑ i, p i * Real.log (p i))
def kl (q p : ι → ℝ) : ℝ := ∑ i, q i * (Real.log (q i) - Real.log (p i))
def tv (p q : ι → ℝ) : ℝ := (∑ i, |p i - q i|) / 2
def drift (p q f : ι → ℝ) : ℝ := ∑ i, (q i - p i) * f i
def gain (r p q : ι → ℝ) : ℝ := ∑ i, r i * (Real.log (q i) - Real.log (p i))

/-- Algebraic identity. The drift is the change in expected native log score. -/
theorem gap_split (p q : ι → ℝ) :
    entropy p - entropy q = kl q p + drift p q (fun i => Real.log (p i)) := by
  unfold entropy kl drift
  simp only [← sum_neg_distrib, ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

theorem gain_split (r p q : ι → ℝ) :
    gain r p q = kl q p + drift q r (fun i => Real.log (q i) - Real.log (p i)) := by
  unfold gain kl drift
  rw [← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

theorem kl_properties {p q : ι → ℝ} (hp : Law p) (hq : Law q) :
    0 ≤ kl q p ∧ (kl q p = 0 ↔ q = p) := by
  let v := fun i => q i * (Real.log (q i) - Real.log (p i)) + (p i - q i)
  have h (i : ι) (_ : i ∈ univ) : 0 ≤ v i := by
    have k := mul_le_mul_of_nonneg_left
      (Real.log_le_sub_one_of_pos (div_pos (hp.1 i) (hq.1 i))) (hq.1 i).le
    rw [Real.log_div (hp.1 i).ne' (hq.1 i).ne', mul_sub (q i) (p i/q i),
      mul_div_cancel₀ _ (hq.1 i).ne'] at k
    unfold v
    linarith
  have he : kl q p = ∑ i, v i := by
    unfold v kl
    rw [sum_add_distrib, sum_sub_distrib, hp.2, hq.2, sub_self, add_zero]
  refine ⟨he.symm ▸ sum_nonneg h, ?_⟩
  constructor
  · intro zero
    rw [he] at zero
    funext i
    have x := (sum_eq_zero_iff_of_nonneg h).mp zero i (mem_univ i)
    unfold v at x
    by_contra ne
    have y := mul_lt_mul_of_pos_left
      (Real.log_lt_sub_one_of_pos (div_pos (hp.1 i) (hq.1 i))
        (fun e => ne ((div_eq_one_iff_eq (hq.1 i).ne').mp e).symm)) (hq.1 i)
    rw [Real.log_div (hp.1 i).ne' (hq.1 i).ne', mul_sub (q i) (p i/q i),
      mul_div_cancel₀ _ (hq.1 i).ne'] at y
    linarith
  · rintro rfl
    simp [kl]

theorem drift_bound (p q f : ι → ℝ) (lo hi : ℝ)
    (mass : ∑ i, p i = ∑ i, q i) (range : ∀ i, lo ≤ f i ∧ f i ≤ hi) :
    |drift p q f| ≤ tv p q * (hi-lo) := by
  have centering : drift p q f = ∑ i, (q i - p i) * (f i - (lo+hi)/2) := by
    simp only [drift, mul_sub (q _ - p _), sum_sub_distrib, ← sum_mul, mass,
      sub_self, zero_mul, sub_zero]
  rw [centering]
  calc
    _ ≤ ∑ i, |(q i - p i) * (f i - (lo+hi)/2)| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, |p i - q i| * ((hi-lo)/2) := by
      apply sum_le_sum
      intro i _
      rw [abs_mul, abs_sub_comm (q i)]
      apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
      exact abs_le.mpr ⟨by linarith [(range i).1], by linarith [(range i).2]⟩
    _ = _ := by unfold tv; rw [← sum_mul]; ring

theorem entropy_tube {p q : ι → ℝ} (hp : Law p) (hq : Law q) (lo hi : ℝ)
    (range : ∀ i, lo ≤ Real.log (p i) ∧ Real.log (p i) ≤ hi) :
    |(entropy p - entropy q) - kl q p| ≤ tv p q * (hi-lo) := by
  rw [gap_split, add_sub_cancel_left]
  exact drift_bound p q _ lo hi (hp.2.trans hq.2.symm) range

/-- The benefit on a true outcome distribution also depends on its
discrepancy from q. The two oscillations refer to different functions. -/
theorem predictive_tube {p q r : ι → ℝ} (hp : Law p) (hq : Law q)
    (hr : ∑ i, r i = 1) (lo hi a b : ℝ)
    (native : ∀ i, lo ≤ Real.log (p i) ∧ Real.log (p i) ≤ hi)
    (change : ∀ i, a ≤ Real.log (q i) - Real.log (p i) ∧
                  Real.log (q i) - Real.log (p i) ≤ b) :
    |gain r p q - (entropy p - entropy q)| ≤
      tv q r * (b-a) + tv p q * (hi-lo) := by
  have d := drift_bound q r (fun i => Real.log (q i) - Real.log (p i)) a b
    (hq.2.trans hr.symm) change
  have e := drift_bound p q (fun i => Real.log (p i)) lo hi (hp.2.trans hq.2.symm) native
  rw [gain_split, gap_split, add_sub_add_left_eq_sub]
  exact (abs_sub _ _).trans (add_le_add d e)

def pair (a : ℝ) (i : Bool) := if i then a else 1-a

theorem pair_law {a : ℝ} (ha : 0 < a) (hA : a < 1) : Law (pair a) := by
  constructor
  · intro i
    cases i <;> simp [pair,ha,sub_pos.mpr hA]
  · simp [pair]

theorem pair_tv (a b : ℝ) : tv (pair a) (pair b) = |a-b| := by
  simp [tv, pair]
  rw [abs_sub_comm b a]
  ring

/-- Any two-point example has equality with the absolute log range. -/
theorem sharp_binary (a b : ℝ) :
    |(entropy (pair a) - entropy (pair b)) - kl (pair b) (pair a)| =
      tv (pair a) (pair b) * |Real.log a - Real.log (1-a)| := by
  rw [gap_split, add_sub_cancel_left, pair_tv, abs_sub_comm a b, ← abs_mul]
  congr 1
  simp [drift, pair]
  ring

/-- At uniform p, the entropy gap equals KL exactly. -/
theorem flat_native {p q : ι → ℝ} (hp : Law p) (hq : Law q) (c : ℝ)
    (flat : ∀ i, Real.log (p i) = c) : entropy p - entropy q = kl q p := by
  have e := entropy_tube hp hq c c fun i => by rw [flat i]; exact ⟨le_rfl, le_rfl⟩
  rw [sub_self, mul_zero] at e
  exact sub_eq_zero.mp (abs_nonpos_iff.mp e)

/-- Two forecasts have the same entropy, TV distance and KL from a
uniform native baseline. The true outcome law is the first forecast.
The two gains have strictly opposite signs for every nonzero tilt. -/
theorem mirror_example {a : ℝ} (ha : 0 < a) (hA : a < 1) (ne : a ≠ 1/2) :
    let p := pair (1/2)
    let q := pair a
    let u := pair (1-a)
    entropy q = entropy u ∧ tv p q = tv p u ∧ kl q p = kl u p ∧
      0 < gain q p q ∧ gain q p u < -gain q p q := by
  intro p q u
  have hp : Law p := pair_law (by norm_num) (by norm_num)
  have hq : Law q := pair_law ha hA
  have hu : Law u := pair_law (sub_pos.mpr hA) (by linarith)
  have flat (i : Bool) : Real.log (p i) = Real.log (1/2) := by
    cases i <;> norm_num [p,pair]
  have same : entropy q = entropy u := by
    simp [entropy, q, u, pair]
    ring
  have dist : tv p q = tv p u := by
    unfold p q u
    rw [pair_tv, pair_tv, show 1/2-(1-a)= -(1/2-a) by ring, abs_neg]
  have samekl : kl q p = kl u p := by
    rw [← flat_native hp hq _ flat, ← flat_native hp hu _ flat, same]
  have pos : 0 < gain q p q := by
    have eq : gain q p q = kl q p := rfl
    have h := kl_properties hp hq
    rw [eq]
    apply lt_of_le_of_ne h.1
    intro he
    have v := congrFun (h.2.mp he.symm) true
    exact ne v
  have prod : a*(1-a) < (1/2:ℝ) * (1/2) := by nlinarith [sq_pos_of_ne_zero (sub_ne_zero.mpr ne)]
  have k := Real.log_lt_log (mul_pos ha (sub_pos.mpr hA)) prod
  rw [Real.log_mul ha.ne' (sub_pos.mpr hA).ne', Real.log_mul (by norm_num : (1/2:ℝ) ≠ 0)
    (by norm_num : (1/2:ℝ) ≠ 0)] at k
  refine ⟨same,dist,samekl,pos,?_⟩
  simp only [gain,flat]
  simp [q,u,pair]
  simp at k
  linarith

def chi (q p : ι → ℝ) := ∑ i, (q i - p i)^2 / p i

theorem kl_upper {p q : ι → ℝ} (hp : Law p) (hq : Law q) :
    kl q p ≤ chi q p := by
  have h : kl q p ≤ ∑ i, ((q i - p i)^2 / p i + (q i - p i)) := by
    apply sum_le_sum
    intro i _
    have bound := mul_le_mul_of_nonneg_left
      (Real.log_le_sub_one_of_pos (div_pos (hq.1 i) (hp.1 i))) (hq.1 i).le
    rw [Real.log_div (hq.1 i).ne' (hp.1 i).ne'] at bound
    apply bound.trans_eq
    have k := hp.1 i
    field_simp
    ring
  rw [sum_add_distrib, sum_sub_distrib, hq.2, hp.2, sub_self, add_zero] at h
  exact h

def path (p q : ι → ℝ) (t : ℝ) (i : ι) := p i + t * (q i - p i)

theorem tangent_error {p q : ι → ℝ} (hp : Law p) (hq : Law q) (t : ℝ)
    (positive : ∀ i, 0 < path p q t i) :
    let remainder := entropy p - entropy (path p q t) -
      t * drift p q (fun i => Real.log (p i))
    0 ≤ remainder ∧ remainder ≤ t^2 * chi q p := by
  have h : Law (path p q t) := by
    refine ⟨positive, ?_⟩
    unfold path
    rw [sum_add_distrib, ← mul_sum, sum_sub_distrib, hp.2,hq.2]
    ring
  have e : drift p (path p q t) (fun i => Real.log (p i)) =
      t * drift p q (fun i => Real.log (p i)) := by
    unfold drift path
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by ring
  have d : chi (path p q t) p = t^2 * chi q p := by
    unfold chi path
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by ring
  dsimp only
  rw [gap_split, e, add_sub_cancel_right]
  exact ⟨(kl_properties hp h).1, (kl_upper hp h).trans_eq d⟩

open Filter Topology

/-- On the simplex the directional derivative is linear drift. The
divergence has vanishing first variation. -/
theorem gap_derivative {p q : ι → ℝ} (hp : Law p) (hq : Law q) :
    HasDerivAt (fun t => entropy p - entropy (path p q t))
      (drift p q (fun i => Real.log (p i))) 0 := by
  have domain : ∀ᶠ t in 𝓝 (0:ℝ), ∀ i, 0 < path p q t i := by
    apply eventually_all.mpr
    intro i
    have cont : Continuous (fun t => path p q t i) :=
      continuous_const.add (continuous_id.mul continuous_const)
    have pos : 0 < path p q 0 i := by simpa [path] using hp.1 i
    exact (cont.tendsto 0).eventually (eventually_gt_nhds pos)
  have base : path p q 0 = p := by funext i; simp [path]
  rw [hasDerivAt_iff_isLittleO_nhds_zero, Asymptotics.isLittleO_iff]
  intro c hc
  have cont : Continuous (fun t : ℝ => |t| * chi q p) := continuous_id.abs.mul continuous_const
  have small : ∀ᶠ t in 𝓝 (0:ℝ), |t| * chi q p < c :=
    (cont.tendsto 0).eventually (eventually_lt_nhds (by simpa using hc : |(0:ℝ)| * chi q p < c))
  apply (domain.and small).mono
  intro t ht
  have k := tangent_error hp hq t ht.1
  simp only [zero_add, base, sub_self, sub_zero, smul_eq_mul, Real.norm_eq_abs]
  rw [abs_of_nonneg k.1]
  apply k.2.trans
  have h := mul_le_mul_of_nonneg_right ht.2.le (abs_nonneg t)
  rw [show t^2 * chi q p = |t| * chi q p * |t| by
    rw [← sq_abs t]; ring]
  exact h

def logit (m : ℝ) := Real.log m - Real.log (1-m)

/-- Compare two membership probabilities with the same token conditionals.
For the observed single-example gain set r to its zero or one label. -/
theorem event_update (r m n : ℝ) :
    gain (pair r) (pair m) (pair n) =
      (r-m)*(logit n-logit m) - kl (pair m) (pair n) := by
  simp [gain, pair, kl, logit]
  ring

/-- No fitting assumption. For a single additive feature set the increment
to the feature times its fitted coefficient. For refits use the full logit change. -/
theorem update_criterion (w r m n inc : ι → ℝ)
    (change : ∀ i, logit (n i) - logit (m i) = inc i) :
    0 < (∑ i, w i * gain (pair (r i)) (pair (m i)) (pair (n i))) ↔
      (∑ i, w i * kl (pair (m i)) (pair (n i))) < ∑ i, w i * ((r i-m i)*inc i) := by
  simp only [event_update, change, mul_sub (w _), sum_sub_distrib, sub_pos]

/-- Nonpositive alignment with the old residual cannot improve the forecast. -/
theorem no_gain (w r m n inc : ι → ℝ)
    (hw : ∀ i, 0 ≤ w i)
    (hm : ∀ i, 0 < m i ∧ m i < 1) (hn : ∀ i, 0 < n i ∧ n i < 1)
    (change : ∀ i, logit (n i) - logit (m i) = inc i)
    (alignment : (∑ i, w i * ((r i-m i)*inc i)) ≤ 0) :
    (∑ i, w i * gain (pair (r i)) (pair (m i)) (pair (n i))) ≤ 0 := by
  have cost : 0 ≤ ∑ i, w i * kl (pair (m i)) (pair (n i)) :=
    sum_nonneg fun i _ => mul_nonneg (hw i)
      (kl_properties (pair_law (hn i).1 (hn i).2) (pair_law (hm i).1 (hm i).2)).1
  exact le_of_not_gt (fun e => (not_lt_of_ge (alignment.trans cost))
      ((update_criterion w r m n inc change).mp e))

#print axioms gap_split
#print axioms gain_split
#print axioms kl_properties
#print axioms drift_bound
#print axioms entropy_tube
#print axioms predictive_tube
#print axioms pair_law
#print axioms pair_tv
#print axioms sharp_binary
#print axioms flat_native
#print axioms mirror_example
#print axioms kl_upper
#print axioms tangent_error
#print axioms gap_derivative
#print axioms event_update
#print axioms update_criterion
#print axioms no_gain
end
end EntropyGap
