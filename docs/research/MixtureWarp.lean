import MixtureCurvature

/-!
At a fixed prefix, b is the native probability of the remembered event and
a is the initial copy share. The two gates agree at residual zero. Their
residuals act on different logits. All probabilities in this file are interior.
-/
namespace MixtureWarp
noncomputable section
open MixtureCurvature

def Interior (x : ℝ) := 0 < x ∧ x < 1
def anchor (b a : ℝ) := b + (1-b)*a
def weight (b a : ℝ) := a / anchor b a
def shift (x d : ℝ) := gate (logit x + d)
def free (b a d : ℝ) := shift (anchor b a) d
def lower (b a d : ℝ) := anchor b (shift a d)
def normalizer (w d : ℝ) := 1-w + w*Real.exp d
def warp (w d : ℝ) := Real.log (normalizer w d)
def undo (w u : ℝ) := Real.log ((Real.exp u - (1-w)) / w)

variable {x b a w d u : ℝ}

theorem remainder (b a : ℝ) : 1-anchor b a = (1-b)*(1-a) := by unfold anchor; ring

theorem anchor_range (hb : Interior b) (ha : Interior a) : Interior (anchor b a) := by
  refine ⟨add_pos hb.1 (mul_pos (sub_pos.mpr hb.2) ha.1), ?_⟩
  exact sub_pos.mp (by rw [remainder]; exact mul_pos (sub_pos.mpr hb.2) (sub_pos.mpr ha.2))

theorem weight_range (hb : Interior b) (ha : Interior a) : Interior (weight b a) := by
  have hs := (anchor_range hb ha).1
  refine ⟨div_pos ha.1 hs, (div_lt_one hs).mpr ?_⟩
  unfold anchor
  linarith [mul_pos hb.1 (sub_pos.mpr ha.2)]

theorem norm_pos (hw : Interior w) (d : ℝ) : 0 < normalizer w d :=
  add_pos (sub_pos.mpr hw.2) (mul_pos hw.1 (Real.exp_pos d))

theorem sigmoid_logit (hx : Interior x) : gate (logit x) = x := by
  have k := sub_pos.mpr hx.2
  rw [gate, logit, Real.exp_sub, Real.exp_log hx.1, Real.exp_log k]
  have l := add_pos one_pos (div_pos hx.1 k)
  field_simp
  ring

theorem shift_odds (hx : Interior x) (d : ℝ) :
    shift x d / (1 - shift x d) = (x/(1-x))*Real.exp d := by
  have h : ∀ t, gate t / (1-gate t) = Real.exp t := by
    intro t
    rw [div_eq_iff (sub_pos.mpr (gate_range t).2).ne']
    unfold gate
    field_simp [(gate_denom t).ne']
    ring
  rw [shift, h, Real.exp_add, logit, Real.exp_sub, Real.exp_log hx.1,
    Real.exp_log (sub_pos.mpr hx.2)]

theorem anchor_odds (hb : Interior b) (ha : Interior a) :
    anchor b a / (1-anchor b a) = (b + a/(1-a))/(1-b) := by
  rw [remainder]
  have h := sub_pos.mpr hb.2
  have k := sub_pos.mpr ha.2
  field_simp
  unfold anchor
  ring

theorem lower_odds (hb : Interior b) (ha : Interior a) (d : ℝ) :
    lower b a d / (1-lower b a d) =
      (anchor b a / (1-anchor b a)) * normalizer (weight b a) d := by
  have sm : Interior (shift a d) := gate_range _
  rw [lower, anchor_odds hb sm, shift_odds ha, remainder]
  unfold normalizer weight
  have h := sub_pos.mpr hb.2
  have k := sub_pos.mpr ha.2
  have s := (anchor_range hb ha).1
  field_simp
  unfold anchor
  ring

theorem log_odds (hx : Interior x) : logit x = Real.log (x/(1-x)) :=
  (Real.log_div hx.1.ne' (sub_pos.mpr hx.2).ne').symm

theorem free_link (b a d : ℝ) :
    logit (free b a d) = logit (anchor b a) + d := logit_gate _

theorem lower_link (hb : Interior b) (ha : Interior a) (d : ℝ) :
    logit (lower b a d) = logit (anchor b a) + warp (weight b a) d := by
  have hl : Interior (lower b a d) := anchor_range hb (gate_range _)
  have hs := anchor_range hb ha
  rw [log_odds hl, lower_odds hb ha, log_odds hs, warp]
  exact Real.log_mul (div_pos hs.1 (sub_pos.mpr hs.2)).ne'
    (norm_pos (weight_range hb ha) d).ne'

theorem same_law (hb : Interior b) (ha : Interior a) (d : ℝ) :
    lower b a d = free b a (warp (weight b a) d) := by
  have hl : Interior (lower b a d) := anchor_range hb (gate_range _)
  rw [free, shift, ← lower_link hb ha d, sigmoid_logit hl]

theorem common_start (hb : Interior b) (ha : Interior a) :
    free b a 0 = anchor b a ∧ lower b a 0 = anchor b a := by
  simp only [free, lower, shift, add_zero, sigmoid_logit (anchor_range hb ha), sigmoid_logit ha,
    and_self]

theorem warp_zero (w : ℝ) : warp w 0 = 0 := by
  simp [warp, normalizer]

theorem warp_mono (hw : Interior w) : StrictMono (warp w) := by
  intro x y h
  apply Real.log_lt_log (norm_pos hw x)
  exact add_lt_add_left (mul_lt_mul_of_pos_left (Real.exp_lt_exp.mpr h) hw.1) _

theorem floor_shift (hb : Interior b) (ha : Interior a) :
    Real.log (1-weight b a) = logit b - logit (anchor b a) := by
  have hs := anchor_range hb ha
  rw [log_odds hb, log_odds hs, ← Real.log_div
    (div_pos hb.1 (sub_pos.mpr hb.2)).ne' (div_pos hs.1 (sub_pos.mpr hs.2)).ne']
  congr 1
  rw [remainder, weight]
  have h := sub_pos.mpr hb.2
  have k := sub_pos.mpr ha.2
  have s := hs.1
  field_simp
  unfold anchor
  ring

theorem above_floor (hw : Interior w) (d : ℝ) :
    Real.log (1-w) < warp w d :=
  Real.log_lt_log (sub_pos.mpr hw.2) (lt_add_of_pos_right _ (mul_pos hw.1 (Real.exp_pos d)))

theorem exact_inverse (hw : Interior w) (hu : Real.log (1-w) < u) :
    warp w (undo w u) = u := by
  have h : 1-w < Real.exp u := by
    simpa only [Real.exp_log (sub_pos.mpr hw.2)] using Real.exp_lt_exp.mpr hu
  rw [warp, normalizer, undo, Real.exp_log (div_pos (sub_pos.mpr h) hw.1),
    mul_div_cancel₀ _ hw.1.ne', add_sub_cancel, Real.log_exp]

theorem free_injective (b a : ℝ) : Function.Injective (free b a) := by
  intro d u h
  have k := congrArg logit h
  rw [free_link, free_link] at k
  exact add_left_cancel k

theorem reachable_iff (hb : Interior b) (ha : Interior a) (u : ℝ) :
    (∃! d, lower b a d = free b a u) ↔ logit b - logit (anchor b a) < u := by
  have hw := weight_range hb ha
  rw [← floor_shift hb ha]
  constructor
  · rintro ⟨d, hd, _⟩
    rw [same_law hb ha] at hd
    exact (above_floor hw d).trans_eq (free_injective b a hd)
  · intro hu
    have inv := exact_inverse hw hu
    refine ⟨undo (weight b a) u, by dsimp only; rw [same_law hb ha, inv], ?_⟩
    intro d hd
    rw [same_law hb ha] at hd
    exact (warp_mono hw).injective ((free_injective b a hd).trans inv.symm)

theorem warp_gradient (hw : Interior w) (d : ℝ) :
    HasDerivAt (warp w) (post (1-w) w d) d := by
  have h := ((Real.hasDerivAt_exp d).const_mul w).const_add (1-w)
  have k := (positive_log (norm_pos hw d)).comp d h
  simpa only [warp, normalizer, post, div_eq_mul_inv, mul_comm, Function.comp_def] using k

theorem warp_slope (hw : Interior w) (d : ℝ) :
    0 < deriv (warp w) d ∧ deriv (warp w) d < 1 := by
  rw [(warp_gradient hw d).deriv]
  exact ⟨div_pos (mul_pos hw.1 (Real.exp_pos d)) (norm_pos hw d),
    (post_range (sub_pos.mpr hw.2) hw.1.le d).2⟩

theorem warp_second (hw : Interior w) (d : ℝ) :
    deriv (deriv (warp w)) d = bern (deriv (warp w) d) := by
  have h : deriv (warp w) = post (1-w) w := funext fun x => (warp_gradient hw x).deriv
  rw [h]
  exact (post_gradient (sub_pos.mpr hw.2) hw.1.le d).deriv

theorem positive_curvature (hw : Interior w) (d : ℝ) :
    0 < deriv (deriv (warp w)) d ∧ deriv (deriv (warp w)) d ≤ 1/4 := by
  rw [warp_second hw]
  have h := warp_slope hw d
  exact ⟨mul_pos h.1 (sub_pos.mpr h.2), bern_bound _⟩

theorem warp_start (hw : Interior w) : HasDerivAt (warp w) w 0 := by
  simpa [post] using warp_gradient hw 0

/-- Every nonzero residual is strictly attenuated in event log odds. -/
theorem step_contraction (hw : Interior w) {x y : ℝ} (hxy : x < y) :
    0 < warp w y - warp w x ∧ warp w y - warp w x < y-x := by
  refine ⟨sub_pos.mpr (warp_mono hw hxy), ?_⟩
  have k : warp w y + x < warp w x + y := by
    apply Real.exp_lt_exp.mp
    rw [Real.exp_add, Real.exp_add, warp, warp, Real.exp_log (norm_pos hw y),
      Real.exp_log (norm_pos hw x)]
    unfold normalizer
    linarith only [mul_lt_mul_of_pos_left (Real.exp_lt_exp.mpr hxy) (sub_pos.mpr hw.2)]
  linarith

theorem above_linear (hw : Interior w) (hd : d ≠ 0) : w*d < warp w d := by
  have ne : warp w d ≠ 0 := fun e => hd ((warp_mono hw).injective (e.trans (warp_zero w).symm))
  have unit : (1-w)*Real.exp (-warp w d) + w*Real.exp (d - warp w d) = 1 := by
    rw [Real.exp_neg, Real.exp_sub, warp, Real.exp_log (norm_pos hw d)]
    have e := norm_pos hw d
    field_simp
    unfold normalizer
    ring
  have l := mul_lt_mul_of_pos_left (Real.add_one_lt_exp (neg_ne_zero.mpr ne)) (sub_pos.mpr hw.2)
  have r := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (d - warp w d)) hw.1.le
  linarith only [l, r, unit]

theorem strict_asymmetry (hw : Interior w) (hd : 0 < d) :
    0 < -warp w (-d) ∧ -warp w (-d) < w*d ∧ w*d < warp w d ∧ warp w d < d := by
  have left := above_linear hw (neg_ne_zero.mpr hd.ne')
  have high := step_contraction hw hd
  have low := step_contraction hw (neg_neg_of_pos hd)
  rw [warp_zero] at high low
  exact ⟨by linarith, by linarith, above_linear hw hd.ne', by linarith⟩

/-- Log probabilities of the two event outcomes are differentiated directly. -/
def eventFisher (m : ℝ → ℝ) (d : ℝ) :=
  m d * (deriv (fun x => Real.log (m x)) d)^2 +
  (1-m d) * (deriv (fun x => Real.log (1-m x)) d)^2

theorem event_scores {m : ℝ → ℝ} {v : ℝ} (hm : Interior (m d))
    (h : HasDerivAt m (bern (m d)*v) d) :
    deriv (fun x => Real.log (m x)) d = (1-m d)*v ∧
      deriv (fun x => Real.log (1-m x)) d = -m d*v := by
  have p := (positive_log hm.1).comp d h
  have q := (positive_log (sub_pos.mpr hm.2)).comp d (h.const_sub 1)
  simp only [Function.comp_def, bern] at p q
  constructor
  · rw [p.deriv]
    have k := hm.1
    field_simp
  · rw [q.deriv]
    have k := sub_pos.mpr hm.2
    field_simp

theorem event_fisher_pullback {m : ℝ → ℝ} {v : ℝ} (hm : Interior (m d))
    (h : HasDerivAt m (bern (m d)*v) d) :
    eventFisher m d = bern (m d) * v^2 := by
  obtain ⟨p, q⟩ := event_scores hm h
  rw [eventFisher, p, q, bern]
  ring

theorem free_gradient (b a d : ℝ) :
    HasDerivAt (free b a) (bern (free b a d)) d := by
  have k := (gate_gradient (logit (anchor b a)+d)).comp d
    ((hasDerivAt_id' d).const_add (logit (anchor b a)))
  rw [mul_one] at k
  exact k

theorem lower_gradient (hb : Interior b) (ha : Interior a) (d : ℝ) :
    HasDerivAt (lower b a) (bern (lower b a d)*deriv (warp (weight b a)) d) d := by
  have g := warp_gradient (weight_range hb ha) d
  have h := (free_gradient b a (warp (weight b a) d)).comp d g
  rw [show lower b a = free b a ∘ warp (weight b a) from funext (same_law hb ha), g.deriv]
  exact h

theorem fisher_free (b a d : ℝ) :
    eventFisher (free b a) d = bern (free b a d) := by
  have hm : Interior (free b a d) := gate_range _
  have h : HasDerivAt (free b a) (bern (free b a d)*1) d := by
    rw [mul_one]; exact free_gradient b a d
  simpa using event_fisher_pullback hm h

/-- Compare Fisher at *identical event forecasts*, including away from initialization. -/
theorem fisher_matched (hb : Interior b) (ha : Interior a) (d : ℝ) :
    eventFisher (lower b a) d = eventFisher (free b a) (warp (weight b a) d) *
      (deriv (warp (weight b a)) d)^2 := by
  have hm : Interior (lower b a d) := anchor_range hb (gate_range _)
  rw [event_fisher_pullback hm (lower_gradient hb ha d), fisher_free, same_law hb ha d]

theorem matched_ratio (hb : Interior b) (ha : Interior a) (d : ℝ) :
    eventFisher (lower b a) d / eventFisher (free b a) (warp (weight b a) d) =
      (deriv (warp (weight b a)) d)^2 := by
  have h := gate_range (logit (anchor b a) + warp (weight b a) d)
  have p : 0 < bern (free b a (warp (weight b a) d)) := mul_pos h.1 (sub_pos.mpr h.2)
  rw [fisher_matched hb ha, fisher_free, mul_div_cancel_left₀ _ p.ne']

theorem local_ratio (hb : Interior b) (ha : Interior a) :
    eventFisher (lower b a) 0 / eventFisher (free b a) 0 = (a / anchor b a)^2 := by
  have e := matched_ratio hb ha 0
  rw [warp_zero, (warp_start (weight_range hb ha)).deriv] at e
  exact e

theorem local_scale (hb : Interior b) (ha : Interior a) :
    eventFisher (free b a) 0 = bern (anchor b a) ∧
    eventFisher (lower b a) 0 = bern (anchor b a)*(weight b a)^2 ∧
    0 < eventFisher (lower b a) 0 ∧ eventFisher (lower b a) 0 < eventFisher (free b a) 0 := by
  rw [fisher_matched hb ha, warp_zero, (warp_start (weight_range hb ha)).deriv,
    fisher_free, (common_start hb ha).1]
  have hs := anchor_range hb ha
  have hw := weight_range hb ha
  have p : 0 < bern (anchor b a) := mul_pos hs.1 (sub_pos.mpr hs.2)
  have k : weight b a ^ 2 < 1 := by nlinarith [hw.1, hw.2]
  exact ⟨rfl, rfl, mul_pos p (sq_pos_of_ne_zero hw.1.ne'), mul_lt_of_lt_one_right p k⟩

/-- The Fisher multiplier is the square of the posterior copy probability
    given a remembered word at the current residual. -/
theorem posterior_multiplier (hb : Interior b) (ha : Interior a) (d : ℝ) :
    deriv (warp (weight b a)) d = shift a d / lower b a d := by
  have ha1 := sub_pos.mpr ha.2
  have den := norm_pos ha d
  have e : shift a d = a*Real.exp d / normalizer a d := by
    rw [shift, gate, Real.exp_add, logit, Real.exp_sub, Real.exp_log ha.1, Real.exp_log ha1]
    have h := add_pos one_pos (mul_pos (div_pos ha.1 ha1) (Real.exp_pos d))
    rw [div_eq_div_iff h.ne' den.ne']
    unfold normalizer
    field_simp
  have hn := norm_pos (weight_range hb ha) d
  have hl : Interior (lower b a d) := anchor_range hb (gate_range _)
  have hs := (anchor_range hb ha).1
  rw [(warp_gradient (weight_range hb ha) d).deriv]
  change weight b a * Real.exp d / normalizer (weight b a) d = _
  rw [div_eq_div_iff hn.ne' hl.1.ne', lower, e]
  change weight b a * Real.exp d * (b + (1-b)*(a * Real.exp d / normalizer a d)) = _
  unfold normalizer weight
  unfold normalizer at den
  field_simp
  unfold anchor
  ring

def binaryKL (p q : ℝ) :=
  p*(Real.log p - Real.log q) + (1-p)*(Real.log (1-p) - Real.log (1-q))

theorem centered_kl (hw : Interior w) (d : ℝ) :
    warp w d - w*d = binaryKL w (post (1-w) w d) := by
  have den := norm_pos hw d
  have a : Real.log w - Real.log (post (1-w) w d) = warp w d - d := by
    change Real.log w - Real.log (w * Real.exp d / normalizer w d) = _
    rw [Real.log_div (mul_pos hw.1 (Real.exp_pos d)).ne' den.ne',
      Real.log_mul hw.1.ne' (Real.exp_pos d).ne', Real.log_exp]
    change Real.log w - (Real.log w + d - warp w d) = _
    ring
  have b : 1-post (1-w) w d = (1-w)/normalizer w d := by
    change 1 - (w*Real.exp d)/normalizer w d = _
    field_simp
    unfold normalizer
    ring
  rw [binaryKL, a, b, Real.log_div (sub_pos.mpr hw.2).ne' den.ne']
  unfold warp
  ring

/-- Updating the logit in two stages agrees with one step at the new slope. -/
theorem rebase (hw : Interior w) (x y : ℝ) :
    warp w y - warp w x = warp (deriv (warp w) x) (y-x) := by
  have hx := norm_pos hw x
  have hy := norm_pos hw y
  rw [(warp_gradient hw x).deriv, warp, warp, ← Real.log_div hy.ne' hx.ne', warp]
  congr 1
  unfold normalizer
  unfold normalizer at hx
  rw [Real.exp_sub, post]
  have he := Real.exp_pos x
  field_simp
  ring

theorem kl_remainder (hw : Interior w) (x y : ℝ) :
    warp w y - warp w x - deriv (warp w) x * (y-x) =
      binaryKL (deriv (warp w) x) (deriv (warp w) y) := by
  have p : Interior (deriv (warp w) x) := warp_slope hw x
  rw [rebase hw x y, centered_kl p]
  have e : post (1 - deriv (warp w) x) (deriv (warp w) x) (y-x) = deriv (warp w) y := by
    have q := (warp_gradient hw y).deriv
    have nx := norm_pos hw x
    have ny := norm_pos hw y
    have np := norm_pos p (y-x)
    change (deriv (warp w) x * Real.exp (y-x)) / normalizer (deriv (warp w) x) (y-x) = _
    have m : normalizer (deriv (warp w) x) (y-x) = normalizer w y / normalizer w x := by
      apply Real.log_injOn_pos np (div_pos ny nx)
      rw [Real.log_div ny.ne' nx.ne']
      exact (rebase hw x y).symm
    rw [m, (warp_gradient hw x).deriv, q, Real.exp_sub]
    have he := Real.exp_pos x
    change w*Real.exp x / normalizer w x * (Real.exp y / Real.exp x) /
      (normalizer w y / normalizer w x) = w*Real.exp y / normalizer w y
    field_simp
  rw [e]

theorem strict_support (hw : Interior w) {x y : ℝ} (hne : y ≠ x) :
    warp w x + deriv (warp w) x * (y-x) < warp w y := by
  have k := above_linear (show Interior (deriv (warp w) x) from warp_slope hw x)
    (sub_ne_zero.mpr hne)
  rw [← rebase hw x y] at k
  linarith

theorem strict_convex (hw : Interior w) : StrictConvexOn ℝ Set.univ (warp w) := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ ne α β hα hβ sum
  simp only [smul_eq_mul]
  let z := α*x+β*y
  have dx : x-z = β*(x-y) := by unfold z; rw [show α = 1-β by linarith]; ring
  have dy : y-z = α*(y-x) := by unfold z; rw [show β = 1-α by linarith]; ring
  have left : x ≠ z := sub_ne_zero.mp (dx.symm ▸ mul_ne_zero hβ.ne' (sub_ne_zero.mpr ne))
  have right : y ≠ z := sub_ne_zero.mp (dy.symm ▸ mul_ne_zero hα.ne' (sub_ne_zero.mpr ne.symm))
  have u := mul_lt_mul_of_pos_left (strict_support hw left) hα
  have v := mul_lt_mul_of_pos_left (strict_support hw right) hβ
  rw [dx] at u
  rw [dy] at v
  change warp w z < _
  linarith only [u, v, congrArg (fun r => r*warp w z) sum]

/-- An exact support criterion with a bounded residual, including zero strength. -/
theorem bounded_reach (hb : Interior b) (ha : Interior a) (R u : ℝ) :
    (∃ d, |d| ≤ R ∧ lower b a d = free b a u) ↔
      warp (weight b a) (-R) ≤ u ∧ u ≤ warp (weight b a) R := by
  have hw := weight_range hb ha
  have mono := warp_mono hw
  constructor
  · rintro ⟨d, hd, he⟩
    rw [same_law hb ha] at he
    rw [← free_injective b a he]
    exact ⟨mono.monotone (abs_le.mp hd).1, mono.monotone (abs_le.mp hd).2⟩
  · rintro ⟨lo, hi⟩
    have k := exact_inverse hw ((above_floor hw (-R)).trans_le lo)
    refine ⟨undo (weight b a) u, abs_le.mpr ⟨?_, ?_⟩, ?_⟩
    · exact mono.le_iff_le.mp (lo.trans_eq k.symm)
    · exact mono.le_iff_le.mp (k.trans_le hi)
    · rw [same_law hb ha, k]

/-- On a fixed anchor, matching the endpoints of an affine residual segment
    forces a mismatch at its midpoint for any nonconstant lower residual. -/
theorem midpoint_obstruction (hb : Interior b) (ha : Interior a) {x y p q : ℝ} (hne : x ≠ y)
    (hx : lower b a x = free b a p) (hy : lower b a y = free b a q) :
    lower b a ((x+y)/2) ≠ free b a ((p+q)/2) := by
  intro hm
  rw [same_law hb ha] at hx hy hm
  have h := (strict_convex (weight_range hb ha)).2 (Set.mem_univ x) (Set.mem_univ y) hne
    (show (0:ℝ) < 1/2 by norm_num) (show (0:ℝ) < 1/2 by norm_num) (by norm_num)
  simp only [smul_eq_mul] at h
  rw [show (1:ℝ)/2*x + 1/2*y = (x+y)/2 by ring,
    free_injective b a hm, free_injective b a hx, free_injective b a hy] at h
  linarith

#print axioms remainder
#print axioms anchor_range
#print axioms weight_range
#print axioms norm_pos
#print axioms sigmoid_logit
#print axioms shift_odds
#print axioms anchor_odds
#print axioms lower_odds
#print axioms log_odds
#print axioms free_link
#print axioms lower_link
#print axioms same_law
#print axioms common_start
#print axioms warp_zero
#print axioms warp_mono
#print axioms floor_shift
#print axioms above_floor
#print axioms exact_inverse
#print axioms free_injective
#print axioms reachable_iff
#print axioms warp_gradient
#print axioms warp_slope
#print axioms warp_second
#print axioms positive_curvature
#print axioms warp_start
#print axioms step_contraction
#print axioms above_linear
#print axioms strict_asymmetry
#print axioms event_scores
#print axioms event_fisher_pullback
#print axioms free_gradient
#print axioms lower_gradient
#print axioms fisher_free
#print axioms fisher_matched
#print axioms matched_ratio
#print axioms local_ratio
#print axioms local_scale
#print axioms posterior_multiplier
#print axioms centered_kl
#print axioms rebase
#print axioms kl_remainder
#print axioms strict_support
#print axioms strict_convex
#print axioms bounded_reach
#print axioms midpoint_obstruction
end
end MixtureWarp
