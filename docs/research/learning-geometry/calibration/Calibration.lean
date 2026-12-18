import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

open Real Set Filter Topology
noncomputable section
namespace Calibration

def k (t : ℝ) := exp (-2 * t ^ 2)
def ce (q p : ℝ) := -q * log p - (1-q) * log (1-p)
def loss (q p : ℝ) := ce q p + (1/10) * (1 - (1-q)*k p - q*k (1-p))
def aux (p : ℝ) := p^2 * (1-p) * k p
def da (p : ℝ) := (2*p - 3*p^2 - 4*p^3*(1-p)) * k p
def score (q p : ℝ) := p - q + (2/5)*((1-q)*aux p - q*aux (1-p))
def ds (q p : ℝ) := 1 + (2/5)*((1-q)*da p + q*da (1-p))
def den (p : ℝ) := 1 + (2/5)*(aux p + aux (1-p))
def corrupt (η r : ℝ) := η + (1-2*η)*r

variable {q r p x y : ℝ}

theorem k_dx (t : ℝ) : HasDerivAt k (-4*t*k t) t := by
  convert (((hasDerivAt_id' t).pow 2).const_mul (-2)).exp using 1
  simp [k]
  ring

theorem aux_dx (t : ℝ) : HasDerivAt aux (da t) t := by
  have h := hasDerivAt_id' t
  convert (((h.pow 2).mul (h.const_sub 1)).mul (k_dx t)) using 1
  simp [da]
  ring

theorem score_dx (q t : ℝ) : HasDerivAt (score q) (ds q t) t := by
  have h := hasDerivAt_id' t
  have ha := (aux_dx (1-t)).comp t (h.const_sub 1)
  convert (h.sub_const q).add
    ((((aux_dx t).const_mul (1-q)).sub (ha.const_mul q)).const_mul (2/5)) using 1
  unfold ds
  ring

theorem ce_dx (q : ℝ) (hp : p ∈ Ioo (0 : ℝ) 1) :
    HasDerivAt (ce q) ((p-q)/(p*(1-p))) p := by
  have h := hasDerivAt_id' p
  have a := hp.1.ne'
  have b := (sub_pos.mpr hp.2).ne'
  convert ((h.log a).const_mul (-q)).sub
    (((h.const_sub 1).log b).const_mul (1-q)) using 1
  field_simp
  ring

theorem loss_dx (q : ℝ) (hp : p ∈ Ioo (0 : ℝ) 1) :
    HasDerivAt (loss q) (score q p / (p*(1-p))) p := by
  have hk := (k_dx (1-p)).comp p ((hasDerivAt_id' p).const_sub 1)
  have a := hp.1.ne'
  have b := (sub_pos.mpr hp.2).ne'
  convert (ce_dx q hp).add
    (((((k_dx p).const_mul (1-q)).const_sub 1).sub (hk.const_mul q)).const_mul (1/10)) using 1
  unfold score aux
  field_simp
  ring

theorem k_bounds (t : ℝ) : 0 < k t ∧ k t ≤ 1 :=
  ⟨exp_pos _, exp_le_one_iff.mpr (by nlinarith [sq_nonneg t])⟩

theorem da_bound (hp : p ∈ Icc (0 : ℝ) 1) : -2 ≤ da p := by
  have ha : -1 ≤ 2*p - 3*p^2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hp.2) hp.1, hp.2]
  have hb : p*(1-p) ≤ 1/4 := by nlinarith [sq_nonneg (p-1/2)]
  have hc : 4*p^3*(1-p) ≤ 1 := by
    nlinarith [mul_le_mul_of_nonneg_left hb (sq_nonneg p), mul_self_le_mul_self hp.1 hp.2]
  have hd : -2 ≤ 2*p - 3*p^2 - 4*p^3*(1-p) := by linarith
  unfold da
  linarith [mul_le_mul_of_nonneg_right hd (k_bounds p).1.le, (k_bounds p).2]

theorem ds_bound (hq : q ∈ Icc (0 : ℝ) 1) (hp : p ∈ Icc (0 : ℝ) 1) :
    1/5 ≤ ds q p := by
  have hm : 1-p ∈ Icc (0 : ℝ) 1 := ⟨sub_nonneg.mpr hp.2, sub_le_self _ hp.1⟩
  unfold ds
  linarith [mul_le_mul_of_nonneg_left (da_bound hp) (sub_nonneg.mpr hq.2),
    mul_le_mul_of_nonneg_left (da_bound hm) hq.1]

/-- A one-sided comparison on a closed interval. -/
theorem increment (f g df dg : ℝ → ℝ) (h : x ≤ y)
    (hf : ∀ t ∈ Icc x y, HasDerivAt f (df t) t)
    (hg : ∀ t ∈ Icc x y, HasDerivAt g (dg t) t)
    (hb : ∀ t ∈ Icc x y, df t ≤ dg t) :
    f y - f x ≤ g y - g x := by
  let B := fun t => g t - g x + f x
  have hB : ∀ t ∈ Icc x y, HasDerivAt B (dg t) t := fun t ht =>
    ((hg t ht).sub_const (g x)).add_const (f x)
  have hi : Ico x y ⊆ Icc x y := fun _ h' => ⟨h'.1, h'.2.le⟩
  have hs : f y ≤ B y := image_le_of_deriv_right_le_deriv_boundary
    (f' := df) (B' := dg)
    (fun t ht => (hf t ht).continuousAt.continuousWithinAt)
    (fun t ht => (hf t (hi ht)).hasDerivWithinAt)
    (by simp [B])
    (fun t ht => (hB t ht).continuousAt.continuousWithinAt)
    (fun t ht => (hB t (hi ht)).hasDerivWithinAt)
    (fun t ht => hb t (hi ht)) ⟨h, le_rfl⟩
  unfold B at hs
  linarith

theorem score_growth (hq : q ∈ Icc (0 : ℝ) 1)
    (hx : x ∈ Icc (0 : ℝ) 1) (hy : y ∈ Icc (0 : ℝ) 1) (h : x ≤ y) :
    (y-x)/5 ≤ score q y - score q x := by
  have hm := increment (fun t => (1/5)*t) (score q) (fun _ => 1/5) (ds q) h
    (fun t _ => by simpa only [mul_one] using (hasDerivAt_id' t).const_mul (1/5))
    (fun t _ => score_dx q t)
    (fun _ ht => ds_bound hq ⟨hx.1.trans ht.1, ht.2.trans hy.2⟩)
  linarith

theorem score_strict (hq : q ∈ Ioo (0 : ℝ) 1) :
    StrictMonoOn (score q) (Ioo (0 : ℝ) 1) := by
  intro a ha b hb hab
  have hs := score_growth (Ioo_subset_Icc_self hq) (Ioo_subset_Icc_self ha)
    (Ioo_subset_Icc_self hb) hab.le
  linarith

theorem root_exists (hq : q ∈ Ioo (0 : ℝ) 1) :
    ∃ p ∈ Ioo (0 : ℝ) 1, score q p = 0 := by
  have hc : ContinuousOn (score q) (Icc 0 1) :=
    fun t _ => (score_dx q t).continuousAt.continuousWithinAt
  have hz : (0 : ℝ) ∈ Ioo (score q 0) (score q 1) := by
    simp [score, aux, hq.1, hq.2]
  exact intermediate_value_Ioo zero_le_one hc hz

def best (q : ℝ) :=
  if h : q ∈ Ioo (0 : ℝ) 1 then Classical.choose (root_exists h) else q

theorem best_spec (hq : q ∈ Ioo (0 : ℝ) 1) :
    best q ∈ Ioo (0 : ℝ) 1 ∧ score q (best q) = 0 := by
  unfold best
  rw [dif_pos hq]
  exact Classical.choose_spec (root_exists hq)

theorem score_zero_iff (hq : q ∈ Ioo (0 : ℝ) 1) (hp : p ∈ Ioo (0 : ℝ) 1) :
    score q p = 0 ↔ p = best q := by
  have h := (score_strict hq).eq_iff_eq hp (best_spec hq).1
  rwa [(best_spec hq).2] at h

def penalty (r x : ℝ) := (2/5)*(x-r)^2

theorem penalty_dx (r t : ℝ) : HasDerivAt (penalty r) (4/5*(t-r)) t := by
  convert (((hasDerivAt_id' t).sub_const r).fun_pow 2).const_mul (2/5) using 1
  simp
  ring

theorem penalty_pos (h : x ≠ r) : 0 < penalty r x :=
  mul_pos (by norm_num) (sq_pos_of_ne_zero (sub_ne_zero.mpr h))

theorem smaller_dx (ht : x ∈ Ioo (0 : ℝ) 1) (h : x ≤ r)
    (hnum : q ≤ (x-r)/5) : q / (x*(1-x)) ≤ 4/5*(x-r) := by
  apply (div_le_iff₀ (mul_pos ht.1 (sub_pos.mpr ht.2))).mpr
  have hu : x*(1-x) ≤ 1/4 := by nlinarith [sq_nonneg (x-1/2)]
  linarith [mul_le_mul_of_nonneg_left hu (sub_nonneg.mpr h)]

theorem larger_dx (ht : x ∈ Ioo (0 : ℝ) 1) (h : r ≤ x)
    (hnum : (x-r)/5 ≤ q) : 4/5*(x-r) ≤ q / (x*(1-x)) := by
  apply (le_div_iff₀ (mul_pos ht.1 (sub_pos.mpr ht.2))).mpr
  have hu : x*(1-x) ≤ 1/4 := by nlinarith [sq_nonneg (x-1/2)]
  linarith [mul_le_mul_of_nonneg_left hu (sub_nonneg.mpr h)]

theorem inside (hx : x ∈ Ioo (0 : ℝ) 1) (hy : y ∈ Ioo (0 : ℝ) 1) :
    Icc x y ⊆ Ioo (0 : ℝ) 1 := fun _ ht =>
  ⟨hx.1.trans_le ht.1, lt_of_le_of_lt ht.2 hy.2⟩

/-- The population objective has global quadratic growth about its unique minimum. -/
theorem risk_gap (hq : q ∈ Ioo (0 : ℝ) 1) (hx : x ∈ Ioo (0 : ℝ) 1) :
    penalty (best q) x ≤ loss q x - loss q (best q) := by
  obtain ⟨hp, hz⟩ := best_spec hq
  have hmin : penalty (best q) (best q) = 0 := by simp [penalty]
  rcases le_total x (best q) with h|h
  · have ht := inside hx hp
    have hm := increment (loss q) (penalty (best q)) (fun t => score q t/(t*(1-t)))
      (fun t => 4/5*(t-best q)) h (fun _ hu => loss_dx q (ht hu))
      (fun t _ => penalty_dx _ t) (fun _ hu => smaller_dx (ht hu) hu.2 (by
        have hs := score_growth (Ioo_subset_Icc_self hq) (Ioo_subset_Icc_self (ht hu))
          (Ioo_subset_Icc_self hp) hu.2
        linarith))
    linarith
  · have ht := inside hp hx
    have hm := increment (penalty (best q)) (loss q) (fun t => 4/5*(t-best q))
      (fun t => score q t/(t*(1-t))) h (fun t _ => penalty_dx _ t)
      (fun _ hu => loss_dx q (ht hu)) (fun _ hu => larger_dx (ht hu) hu.1 (by
        have hs := score_growth (Ioo_subset_Icc_self hq) (Ioo_subset_Icc_self hp)
          (Ioo_subset_Icc_self (ht hu)) hu.1
        linarith))
    linarith

theorem unique_min (hq : q ∈ Ioo (0 : ℝ) 1) (hx : x ∈ Ioo (0 : ℝ) 1)
    (h : x ≠ best q) : loss q (best q) < loss q x := by
  linarith [risk_gap hq hx, penalty_pos h]

theorem ce_left (hx : x ∈ Ioo (0 : ℝ) 1) (hy : y ∈ Ioo (0 : ℝ) 1)
    (h : x < y) (hr : y ≤ r) : ce r y < ce r x := by
  have ht := inside hx hy
  have hm := increment (ce r) (penalty y) (fun t => (t-r)/(t*(1-t)))
    (fun t => 4/5*(t-y)) h.le (fun _ hu => ce_dx r (ht hu))
    (fun t _ => penalty_dx _ t) (fun _ hu => smaller_dx (ht hu) hu.2 (by linarith [hu.2]))
  have hy0 : penalty y y = 0 := by simp [penalty]
  linarith [penalty_pos h.ne]

theorem ce_right (hx : x ∈ Ioo (0 : ℝ) 1) (hy : y ∈ Ioo (0 : ℝ) 1)
    (h : x < y) (hr : r ≤ x) : ce r x < ce r y := by
  have ht := inside hx hy
  have hm := increment (penalty x) (ce r) (fun t => 4/5*(t-x))
    (fun t => (t-r)/(t*(1-t))) h.le (fun t _ => penalty_dx _ t)
    (fun _ hu => ce_dx r (ht hu)) (fun _ hu => larger_dx (ht hu) hu.1 (by linarith [hu.1]))
  have hx0 : penalty x x = 0 := by simp [penalty]
  linarith [penalty_pos h.ne']

theorem ce_opt (hr : r ∈ Ioo (0 : ℝ) 1) (hx : x ∈ Ioo (0 : ℝ) 1)
    (h : x ≠ r) : ce r r < ce r x := by
  rcases lt_or_gt_of_ne h with h|h
  · exact ce_left hx hr h le_rfl
  · exact ce_right hr hx h le_rfl

theorem diagonal (q : ℝ) : score q q = (2/5)*(q*(1-q))^2*(k q-k (1-q)) := by
  unfold score aux
  ring

theorem mirror (hp : p ∈ Ioo (0 : ℝ) 1) : 1-p ∈ Ioo (0 : ℝ) 1 :=
  ⟨sub_pos.mpr hp.2, sub_lt_self _ hp.1⟩

theorem best_mirror (hq : q ∈ Ioo (0 : ℝ) 1) : best (1-q) = 1-best q := by
  apply Eq.symm
  apply (score_zero_iff (mirror hq) (mirror (best_spec hq).1)).mp
  have hm : score (1-q) (1-best q) = -score q (best q) := by
    unfold score
    rw [sub_sub_cancel, sub_sub_cancel]
    ring
  rw [hm, (best_spec hq).2, neg_zero]

theorem best_center : best (1/2) = 1/2 := by
  have hh : (1:ℝ)/2 ∈ Ioo (0:ℝ) 1 := by constructor <;> norm_num
  have hm := best_mirror hh
  rw [show (1:ℝ) - 1/2 = 1/2 by norm_num] at hm
  linarith

theorem sharpen_high (hq : q ∈ Ioo (0 : ℝ) 1) (h : 1/2 < q) : q < best q := by
  apply ((score_strict hq).lt_iff_lt hq (best_spec hq).1).mp
  rw [diagonal, (best_spec hq).2]
  have hk : k q < k (1-q) := exp_lt_exp.mpr (by nlinarith)
  exact mul_neg_of_pos_of_neg
    (mul_pos (by norm_num) (pow_pos (mul_pos hq.1 (sub_pos.mpr hq.2)) _)) (sub_neg.mpr hk)

theorem sharpen_low (hq : q ∈ Ioo (0 : ℝ) 1) (h : q < 1/2) : best q < q := by
  have hm := sharpen_high (mirror hq) (by linarith)
  rw [best_mirror hq] at hm
  linarith

theorem clean_harm (hq : q ∈ Ioo (0 : ℝ) 1) (h : q ≠ 1/2) :
    ce q q < ce q (best q) := by
  apply ce_opt hq (best_spec hq).1
  rcases lt_or_gt_of_ne h with h|h
  · exact (sharpen_low hq h).ne
  · exact (sharpen_high hq h).ne'

theorem den_large (hp : p ∈ Ioo (0 : ℝ) 1) : 1 < den p := by
  have ha : ∀ t ∈ Ioo (0:ℝ) 1, 0 < aux t := fun t ht =>
    mul_pos (mul_pos (pow_pos ht.1 _) (sub_pos.mpr ht.2)) (k_bounds t).1
  unfold den
  linarith [ha _ hp, ha _ (mirror hp)]

theorem shift (r q p : ℝ) : score q p = score r p + (r-q)*den p := by
  unfold score den
  ring

theorem kernel_delta (h : 1/2 < r) : k (1-r) - k r ≤ 4*r-2 := by
  have he : k r = k (1-r)*exp (2-4*r) := by
    unfold k
    rw [← exp_add]
    congr 1
    ring
  rw [he]
  linarith [mul_le_mul_of_nonneg_left (add_one_le_exp (2-4*r)) (k_bounds (1-r)).1.le,
    mul_le_mul_of_nonneg_right (k_bounds (1-r)).2 (show 0 ≤ 4*r-2 by linarith)]

theorem diagonal_bound (hr : r ∈ Ioo (0 : ℝ) 1) (h : 1/2 < r) :
    -(2*r-1)/20 ≤ score r r := by
  have hb : r*(1-r) ≤ 1/4 := by nlinarith [sq_nonneg (r-1/2)]
  have hs : (r*(1-r))^2 ≤ 1/16 := by
    nlinarith [mul_self_le_mul_self (mul_pos hr.1 (sub_pos.mpr hr.2)).le hb]
  rw [diagonal]
  linarith [mul_le_mul_of_nonneg_left (kernel_delta h) (sq_nonneg (r*(1-r))),
    mul_le_mul_of_nonneg_right hs (show 0 ≤ 4*r-2 by linarith)]

variable {η : ℝ}

theorem corrupt_interior (hr : r ∈ Ioo (0 : ℝ) 1) (hη : η ∈ Ico (0:ℝ) (1/2)) :
    corrupt η r ∈ Ioo (0:ℝ) 1 := by
  have hm : 0 < 1-2*η := by linarith [hη.2]
  unfold corrupt
  constructor
  · linarith [mul_pos hm hr.1, hη.1]
  · linarith [mul_pos hm (sub_pos.mpr hr.2), hη.1]

theorem corrupt_center (η : ℝ) : corrupt η (1/2) = 1/2 := by
  unfold corrupt
  ring

theorem corrupt_mirror (η r : ℝ) : corrupt η (1-r) = 1-corrupt η r := by
  unfold corrupt
  ring

theorem noisy_interior (hr : r ∈ Ioo (0 : ℝ) 1) (hη : η ∈ Ico (1/20:ℝ) (1/2)) :
    corrupt η r ∈ Ioo (0:ℝ) 1 := corrupt_interior hr ⟨by linarith [hη.1], hη.2⟩

/-- Five percent is a sufficient threshold, with no claim of sharpness. -/
theorem noisy_high (hr : r ∈ Ioo (0 : ℝ) 1) (h : 1/2 < r)
    (hη : η ∈ Ico (1/20:ℝ) (1/2)) :
    1/2 < corrupt η r ∧ corrupt η r < best (corrupt η r) ∧ best (corrupt η r) < r := by
  have hq := noisy_interior hr hη
  have hm : 1/2 < corrupt η r := by
    unfold corrupt
    linarith [mul_pos (show 0 < 1-2*η by linarith [hη.2]) (sub_pos.mpr h)]
  refine ⟨hm, sharpen_high hq hm, ?_⟩
  apply ((score_strict hq).lt_iff_lt (best_spec hq).1 hr).mp
  rw [(best_spec hq).2, shift r (corrupt η r) r]
  have hs : (2*r-1)/20 ≤ r-corrupt η r := by
    unfold corrupt
    linarith [mul_le_mul_of_nonneg_right hη.1 (show 0 ≤ 2*r-1 by linarith)]
  have hd := mul_lt_mul_of_pos_left (den_large hr)
    (show 0 < r-corrupt η r by linarith)
  linarith [diagonal_bound hr h]

theorem noisy_low (hr : r ∈ Ioo (0 : ℝ) 1) (h : r < 1/2)
    (hη : η ∈ Ico (1/20:ℝ) (1/2)) :
    r < best (corrupt η r) ∧ best (corrupt η r) < corrupt η r ∧ corrupt η r < 1/2 := by
  have hm := noisy_high (mirror hr) (by linarith) hη
  rw [corrupt_mirror, best_mirror (noisy_interior hr hη)] at hm
  obtain ⟨h1,h2,h3⟩ := hm
  exact ⟨by linarith, by linarith, by linarith⟩

theorem noisy_benefit (hr : r ∈ Ioo (0 : ℝ) 1) (h : r ≠ 1/2)
    (hη : η ∈ Ico (1/20:ℝ) (1/2)) :
    ce r r < ce r (best (corrupt η r)) ∧ ce r (best (corrupt η r)) < ce r (corrupt η r) := by
  have hq := noisy_interior hr hη
  have hp := (best_spec hq).1
  rcases lt_or_gt_of_ne h with h|h
  · obtain ⟨h1,h2,_⟩ := noisy_low hr h hη
    exact ⟨ce_opt hr hp h1.ne', ce_right hp hq h2 h1.le⟩
  · obtain ⟨_,h2,h3⟩ := noisy_high hr h hη
    exact ⟨ce_opt hr hp h3.ne, ce_left hq hp h2 h3.le⟩

theorem twenty_percent (hr : r ∈ Ioo (0 : ℝ) 1) (h : r ≠ 1/2) :
    ce r r < ce r (best ((1/5)+(3/5)*r)) ∧
    ce r (best ((1/5)+(3/5)*r)) < ce r ((1/5)+(3/5)*r) := by
  rw [show (1/5)+(3/5)*r = corrupt (1/5) r by unfold corrupt; ring]
  exact noisy_benefit hr h (by constructor <;> norm_num)

/-- Ranking across inputs is preserved too. -/
theorem best_strict : StrictMonoOn best (Ioo (0:ℝ) 1) := by
  intro a ha b hb hab
  apply ((score_strict hb).lt_iff_lt (best_spec ha).1 (best_spec hb).1).mp
  rw [shift a b (best a), (best_spec ha).2, (best_spec hb).2]
  have hd := den_large (best_spec ha).1
  linarith [mul_neg_of_neg_of_pos (sub_neg.mpr hab) (show 0 < den (best a) by linarith)]

theorem best_stable (hq : q ∈ Ioo (0 : ℝ) 1) (hr : r ∈ Ioo (0 : ℝ) 1) :
    |best r - best q| ≤ (5*den (best q))*|r-q| := by
  have hs := shift q r (best q)
  rw [(best_spec hq).2] at hs
  have hq' := Ioo_subset_Icc_self (best_spec hq).1
  have hr' := Ioo_subset_Icc_self (best_spec hr).1
  have hz := (best_spec hr).2
  rcases le_total q r with h|h
  · have hm := best_strict.monotoneOn hq hr h
    rw [abs_of_nonneg (sub_nonneg.mpr hm), abs_of_nonneg (sub_nonneg.mpr h)]
    linarith [score_growth (Ioo_subset_Icc_self hr) hq' hr' hm]
  · have hm := best_strict.monotoneOn hr hq h
    rw [abs_of_nonpos (sub_nonpos.mpr hm), abs_of_nonpos (sub_nonpos.mpr h)]
    linarith [score_growth (Ioo_subset_Icc_self hr) hr' hq' hm]

theorem best_cont (hq : q ∈ Ioo (0 : ℝ) 1) : ContinuousAt best q := by
  apply tendsto_iff_dist_tendsto_zero.mpr
  have hc : ContinuousAt (fun r => 5*den (best q)*|r-q|) q :=
    continuousAt_const.mul (continuousAt_id.sub continuousAt_const).abs
  apply squeeze_zero' (Eventually.of_forall fun _ => dist_nonneg) _ (g := fun r => 5*den (best q)*|r-q|)
  · simpa using hc.tendsto
  · exact eventually_of_mem (Ioo_mem_nhds hq.1 hq.2) fun r hr => by
      rw [Real.dist_eq]
      exact best_stable hq hr

/-- For every fixed noncentral rate there is a neighborhood of zero noise where
    the auxiliary still strictly worsens clean-label log loss. -/
theorem weak_noise_harm (hr : r ∈ Ioo (0 : ℝ) 1) (h : r ≠ 1/2) :
    ∀ᶠ u : ℝ in 𝓝 0, ce r (corrupt u r) < ce r (best (corrupt u r)) := by
  have hc : ContinuousAt (fun u => corrupt u r) 0 :=
    continuousAt_id.add ((continuousAt_const.sub (continuousAt_const.mul continuousAt_id)).mul
      continuousAt_const)
  have hid : corrupt 0 r = r := by simp [corrupt]
  have hq : corrupt 0 r ∈ Ioo (0:ℝ) 1 := hid.symm ▸ hr
  have h1 := (ce_dx r hq).continuousAt.comp (f := fun u => corrupt u r) hc
  have h2 := (ce_dx r (best_spec hq).1).continuousAt.comp (f := fun u => best (corrupt u r))
    ((best_cont hq).comp (f := fun u => corrupt u r) hc)
  apply h1.eventually_lt h2
  simp only [Function.comp_apply, hid]
  exact clean_harm hr h

def link (t : ℝ) := score 0 t / den t

theorem inverse_link (hq : q ∈ Ioo (0 : ℝ) 1) : link (best q) = q := by
  have hd := den_large (best_spec hq).1
  apply (div_eq_iff (show den (best q) ≠ 0 by linarith)).mpr
  rw [shift q 0 (best q), (best_spec hq).2]
  ring

theorem den_dx (t : ℝ) : HasDerivAt den ((2/5)*(da t-da (1-t))) t := by
  have ha := (aux_dx (1-t)).comp t ((hasDerivAt_id' t).const_sub 1)
  convert (((aux_dx t).add ha).const_mul (2/5)).const_add 1 using 1
  ring

theorem link_center_dx : HasDerivAt link (den (1/2))⁻¹ (1/2) := by
  have hh : (1:ℝ)/2 ∈ Ioo (0:ℝ) 1 := by constructor <;> norm_num
  have hn : den (1/2) ≠ 0 := by linarith [den_large hh]
  have hd : ds 0 (1/2) = 1 := by norm_num [ds, da]
  convert (score_dx 0 (1/2)).fun_div (den_dx (1/2)) hn using 1
  rw [hd, show (1:ℝ)-1/2 = 1/2 by norm_num]
  field_simp
  ring

theorem best_center_dx :
    HasDerivAt best (1+(1/10)*exp (-(1/2))) (1/2) := by
  have hh : (1:ℝ)/2 ∈ Ioo (0:ℝ) 1 := by constructor <;> norm_num
  have hn : den (1/2) ≠ 0 := by linarith [den_large hh]
  have hlink : HasDerivAt link (den (1/2))⁻¹ (best (1/2)) := by
    rw [best_center]
    exact link_center_dx
  have h := HasDerivAt.of_local_left_inverse (best_cont hh) hlink (inv_ne_zero hn)
    (eventually_of_mem (Ioo_mem_nhds hh.1 hh.2) (fun _ hu => inverse_link hu))
  rw [inv_inv] at h
  convert h using 1
  norm_num [den, aux, k]
  ring

theorem corrupted_center_dx (η : ℝ) :
    HasDerivAt (fun t => best (corrupt η t))
      ((1+(1/10)*exp (-(1/2))) * (1-2*η)) (1/2) := by
  have hc : HasDerivAt (corrupt η) (1-2*η) (1/2) := by
    convert (((hasDerivAt_id' ((1:ℝ)/2)).const_mul (1-2*η)).const_add η) using 1
    ring
  have hb : HasDerivAt best (1+(1/10)*exp (-(1/2))) (corrupt η (1/2)) := by
    rw [corrupt_center]
    exact best_center_dx
  exact hb.comp _ hc

/-- Rate at which the sharpened optimum lands exactly on the true probability.
    This definition is used only away from a tie. -/
def critical (r : ℝ) := (r-link r)/(2*r-1)

theorem critical_identity (h : r ≠ 1/2) :
    corrupt (critical r) r = link r := by
  have hd : 2*r-1 ≠ 0 := by intro hc; apply h; linarith
  calc
    _ = r - critical r * (2*r-1) := by unfold corrupt; ring
    _ = link r := by rw [critical, div_mul_cancel₀ _ hd]; ring

theorem critical_iff (hr : r ∈ Ioo (0 : ℝ) 1) (h : r ≠ 1/2)
    (hη : η ∈ Ico (0:ℝ) (1/2)) :
    best (corrupt η r) = r ↔ η = critical r := by
  have hq := corrupt_interior hr hη
  constructor
  · intro he
    rw [critical, ← he, inverse_link hq, he]
    apply (eq_div_iff (show 2*r-1 ≠ 0 by intro hc; apply h; linarith)).mpr
    unfold corrupt
    ring
  · intro he
    apply Eq.symm
    apply (score_zero_iff hq hr).mp
    rw [he, critical_identity h, shift 0 (link r) r]
    have hd : den r ≠ 0 := by linarith [den_large hr]
    unfold link
    rw [zero_sub, neg_mul, div_mul_cancel₀ _ hd, add_neg_cancel]

theorem critical_interior (hr : r ∈ Ioo (0 : ℝ) 1) (h : r ≠ 1/2) :
    critical r ∈ Ioo (0:ℝ) (1/20) := by
  have hi : ∀ u ∈ Icc (0:ℝ) (1/20), u ∈ Ico (0:ℝ) (1/2) :=
    fun _ hu => ⟨hu.1, by linarith [hu.2]⟩
  have hc : ContinuousOn (fun u => best (corrupt u r)) (Icc (0:ℝ) (1/20)) := by
    intro u hu
    have hb : ContinuousAt (fun v => corrupt v r) u :=
      continuousAt_id.add ((continuousAt_const.sub (continuousAt_const.mul continuousAt_id)).mul
        continuousAt_const)
    exact ((best_cont (corrupt_interior hr (hi u hu))).comp
      (f := fun v => corrupt v r) hb).continuousWithinAt
  have he : (1/20:ℝ) ∈ Ico (1/20:ℝ) (1/2) := by constructor <;> norm_num
  have hex : ∃ u ∈ Ioo (0:ℝ) (1/20), best (corrupt u r) = r := by
    rcases lt_or_gt_of_ne h with h'|h'
    · apply intermediate_value_Ioo (by norm_num) hc
      exact ⟨by simpa [corrupt] using sharpen_low hr h', (noisy_low hr h' he).1⟩
    · apply intermediate_value_Ioo' (by norm_num) hc
      exact ⟨(noisy_high hr h' he).2.2, by simpa [corrupt] using sharpen_high hr h'⟩
  obtain ⟨u, hu, hu'⟩ := hex
  rwa [← (critical_iff hr h (hi u (Ioo_subset_Icc_self hu))).mp hu']

/-- Positive product means the optimum is on the center-facing side of truth.
    A noncentral truth and noise below half preserve the choice. -/
theorem partial_iff (hr : r ∈ Ioo (0 : ℝ) 1) (h : r ≠ 1/2)
    (hη : η ∈ Ico (0:ℝ) (1/2)) :
    0 < (2*r-1)*(r-best (corrupt η r)) ↔ critical r < η := by
  have hi := critical_interior hr h
  have hc : critical r ∈ Ico (0:ℝ) (1/2) := ⟨hi.1.le, by linarith [hi.2]⟩
  have hz := (critical_iff hr h hc).mpr rfl
  have hq := corrupt_interior hr hη
  have hk := corrupt_interior hr hc
  have hid : corrupt (critical r) r - corrupt η r = (2*r-1)*(η-critical r) := by
    unfold corrupt
    ring
  rcases lt_or_gt_of_ne h with h'|h'
  · have hn : 2*r-1 < 0 := by linarith
    have ht := best_strict.lt_iff_lt hk hq
    rw [hz] at ht
    have he : (1-2*r)*(best (corrupt η r)-r) =
        (2*r-1)*(r-best (corrupt η r)) := by ring
    have hp : 0 < 1-2*r := by linarith only [hn]
    have he' : corrupt η r - corrupt (critical r) r = (1-2*r)*(η-critical r) := by
      linarith only [hid]
    rw [← he, mul_pos_iff_of_pos_left hp, sub_pos, ht, ← sub_pos, he',
      mul_pos_iff_of_pos_left hp, sub_pos]
  · have hp : 0 < 2*r-1 := by linarith
    have ht := best_strict.lt_iff_lt hq hk
    rw [hz] at ht
    rw [mul_pos_iff_of_pos_left hp, sub_pos, ht, ← sub_pos, hid,
      mul_pos_iff_of_pos_left hp, sub_pos]

end Calibration

#print axioms Calibration.k_dx
#print axioms Calibration.aux_dx
#print axioms Calibration.score_dx
#print axioms Calibration.ce_dx
#print axioms Calibration.loss_dx
#print axioms Calibration.k_bounds
#print axioms Calibration.da_bound
#print axioms Calibration.ds_bound
#print axioms Calibration.increment
#print axioms Calibration.score_growth
#print axioms Calibration.score_strict
#print axioms Calibration.root_exists
#print axioms Calibration.best_spec
#print axioms Calibration.score_zero_iff
#print axioms Calibration.penalty_dx
#print axioms Calibration.penalty_pos
#print axioms Calibration.smaller_dx
#print axioms Calibration.larger_dx
#print axioms Calibration.inside
#print axioms Calibration.risk_gap
#print axioms Calibration.unique_min
#print axioms Calibration.ce_left
#print axioms Calibration.ce_right
#print axioms Calibration.ce_opt
#print axioms Calibration.diagonal
#print axioms Calibration.mirror
#print axioms Calibration.best_mirror
#print axioms Calibration.best_center
#print axioms Calibration.sharpen_high
#print axioms Calibration.sharpen_low
#print axioms Calibration.clean_harm
#print axioms Calibration.den_large
#print axioms Calibration.shift
#print axioms Calibration.kernel_delta
#print axioms Calibration.diagonal_bound
#print axioms Calibration.corrupt_interior
#print axioms Calibration.corrupt_center
#print axioms Calibration.corrupt_mirror
#print axioms Calibration.noisy_interior
#print axioms Calibration.noisy_high
#print axioms Calibration.noisy_low
#print axioms Calibration.noisy_benefit
#print axioms Calibration.twenty_percent
#print axioms Calibration.best_strict
#print axioms Calibration.best_stable
#print axioms Calibration.best_cont
#print axioms Calibration.weak_noise_harm
#print axioms Calibration.inverse_link
#print axioms Calibration.den_dx
#print axioms Calibration.link_center_dx
#print axioms Calibration.best_center_dx
#print axioms Calibration.corrupted_center_dx
#print axioms Calibration.critical_identity
#print axioms Calibration.critical_iff
#print axioms Calibration.critical_interior
#print axioms Calibration.partial_iff
