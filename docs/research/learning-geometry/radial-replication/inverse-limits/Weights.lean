import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith

/-! Sharp event bounds for separately weighted anchored training and partner mixing. -/
namespace AnchorWeights
noncomputable section
open Finset Real

structure Weights (β l : ℝ) : Prop where
  beta : 0 < β
  cap : β ≤ 1
  partner : 0 < l
  neural : l < 1

variable {β l a : ℝ} {I : Type*} [Fintype I] {p c : I → ℝ}

structure Law (p : I → ℝ) : Prop where
  nonneg : ∀ i, 0 ≤ p i
  total : ∑ i, p i = 1

def bonus (β l x y : ℝ) := l*(1-β)*x*y / ((1-l)*x + β*l*y)
def raw (β l x y : ℝ) := x + bonus β l x y
def Z (β l : ℝ) (p c : I → ℝ) := ∑ i, raw β l (p i) (c i)
def decode (β l : ℝ) (p c : I → ℝ) (i : I) := raw β l (p i) (c i) / Z β l p c
def envelope (β l a : ℝ) := l*(1-β)*a*(1-a)/(a+β*l*(1-a))
def peak (β l : ℝ) := l*(1-β)/(1+√(β*l))^2
def arg (β l : ℝ) := √(β*l)/(1+√(β*l))

theorem positive_denom (h : Weights β l) {x y : ℝ} (hx : 0 < x) (hy : 0 ≤ y) :
    0 < (1-l)*x + β*l*y :=
  add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr h.neural) hx)
    (mul_nonneg (mul_pos h.beta h.partner).le hy)

theorem raw_ratio (h : Weights β l) {x y : ℝ} (hx : 0 < x) (hy : 0 ≤ y) :
    raw β l x y = x*((1-l)*x+l*y)/((1-l)*x+β*l*y) := by
  have hd := positive_denom h hx hy
  rw [raw, bonus, eq_div_iff hd.ne', add_mul, div_mul_cancel₀ _ hd.ne']
  ring

theorem ge_zero (h : Weights β l) {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    0 ≤ bonus β l x y := by
  have := h.partner
  have := h.beta
  have : 0 ≤ 1-β := sub_nonneg.mpr h.cap
  have : 0 < 1-l := sub_pos.mpr h.neural
  unfold bonus
  positivity

theorem Z_pos (h : Weights β l) (hp : Law p) (hc : Law c) : 0 < Z β l p c := by
  simp only [Z, raw, sum_add_distrib, hp.total]
  exact add_pos_of_pos_of_nonneg one_pos
    (sum_nonneg fun i _ => ge_zero h (hp.nonneg i) (hc.nonneg i))

theorem normalized (h : Weights β l) (hp : Law p) (hc : Law c) :
    Law (decode β l p c) := by
  have hz := Z_pos h hp hc
  refine ⟨fun i => div_nonneg (add_nonneg (hp.nonneg i)
    (ge_zero h (hp.nonneg i) (hc.nonneg i))) hz.le, ?_⟩
  simp only [decode, div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ hz.ne'

theorem mass (hp : Law p) (s : Finset I) :
    0 ≤ ∑ i ∈ s, p i ∧ ∑ i ∈ s, p i ≤ 1 :=
  ⟨sum_nonneg fun i _ => hp.nonneg i, (sum_le_univ_sum_of_nonneg hp.nonneg).trans_eq hp.total⟩

theorem tangent (h : Weights β l) (a : ℝ) {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    ((1-l)*a+β*l)^2 * bonus β l x y ≤ l*(1-β)*(β*l*x+(1-l)*a^2*y) := by
  have hw : 0 < 1-l := sub_pos.mpr h.neural
  have hk := mul_nonneg h.partner.le (sub_nonneg.mpr h.cap)
  have hb := mul_pos h.beta h.partner
  rcases hx.eq_or_lt with h0|h0
  · simpa [← h0, bonus] using
      mul_nonneg hk (mul_nonneg (mul_nonneg hw.le (sq_nonneg a)) hy)
  rw [bonus, ← mul_div_assoc, div_le_iff₀ (positive_denom h h0 hy)]
  have sq := mul_nonneg (mul_nonneg (mul_nonneg hk hb.le) hw.le) (sq_nonneg (x-a*y))
  linarith only [sq]

theorem inside (h : Weights β l) (hp : Law p) (hc : Law c) (s : Finset I)
    (ha : ∑ i ∈ s, p i = a) :
    ((1-l)*a+β*l) * (∑ i ∈ s, bonus β l (p i) (c i)) ≤ l*(1-β)*a := by
  have bound := sum_le_sum (s := s) (fun i _ => tangent h a (hp.nonneg i) (hc.nonneg i))
  simp only [← mul_sum, sum_add_distrib, ha] at bound
  have hw := sub_pos.mpr h.neural
  have hb := mul_pos h.beta h.partner
  have ha0 : 0 ≤ a := ha ▸ (mass hp s).1
  have hd := add_pos_of_nonneg_of_pos (mul_nonneg hw.le ha0) hb
  have hk := mul_nonneg h.partner.le (sub_nonneg.mpr h.cap)
  have aux := mul_le_mul_of_nonneg_left (mass hc s).2
    (mul_nonneg hk (mul_nonneg hw.le (sq_nonneg a)))
  apply (mul_le_mul_iff_right₀ hd).mp
  linarith only [bound, aux]

theorem denom_event (h : Weights β l) (ha : 0 ≤ a) :
    0 < a+β*l*(1-a) := by
  have hbl := lt_of_le_of_lt (mul_le_of_le_one_left h.partner.le h.cap) h.neural
  linarith only [mul_nonneg (sub_pos.mpr hbl).le ha, mul_pos h.beta h.partner]

theorem event (h : Weights β l) (hp : Law p) (hc : Law c) (s : Finset I)
    (ha : ∑ i ∈ s, p i = a) :
    (∑ i ∈ s, decode β l p c i) - a ≤ envelope β l a := by
  let t := ∑ i ∈ s, bonus β l (p i) (c i)
  have ha0 : 0 ≤ a := ha ▸ (mass hp s).1
  have ha1 : a ≤ 1 := ha ▸ (mass hp s).2
  have ht : 0 ≤ t := sum_nonneg (fun i _ => ge_zero h (hp.nonneg i) (hc.nonneg i))
  have bound : ((1-l)*a+β*l)*t ≤ l*(1-β)*a := inside h hp hc s ha
  have hz : 1+t ≤ Z β l p c := by
    simp only [Z, raw, sum_add_distrib, hp.total]
    exact add_le_add_left (sum_le_univ_sum_of_nonneg
      fun i => ge_zero h (hp.nonneg i) (hc.nonneg i)) _
  have sum : ∑ i ∈ s, decode β l p c i = (a+t)/Z β l p c := by
    simp only [decode, div_eq_mul_inv, ← sum_mul, raw, sum_add_distrib, ha, t]
  rw [sum]
  have hn := add_pos_of_pos_of_nonneg one_pos ht
  calc
    _ ≤ (a+t)/(1+t) - a := sub_le_sub_right (div_le_div_of_nonneg_left
      (add_nonneg ha0 ht) hn hz) _
    _ = t*(1-a)/(1+t) := by
      rw [div_sub' hn.ne']
      ring
    _ ≤ envelope β l a := by
      rw [envelope, div_le_div_iff₀ hn (denom_event h ha0)]
      linarith only [mul_le_mul_of_nonneg_right bound (sub_nonneg.mpr ha1)]

theorem envelope_le (h : Weights β l) (ha : 0 ≤ a) :
    envelope β l a ≤ peak β l := by
  let s := √(β*l)
  have hs : s^2 = β*l := sq_sqrt (mul_pos h.beta h.partner).le
  have hk := mul_nonneg h.partner.le (sub_nonneg.mpr h.cap)
  have hsq : (1+s)^2*a*(1-a) ≤ a+β*l*(1-a) := by
    rw [← hs]
    linarith only [sq_nonneg ((1+s)*a-s)]
  have hpos : 0 < (1+s)^2 := by unfold s; positivity
  rw [envelope, peak, div_le_div_iff₀ (denom_event h ha) hpos]
  change _ * (1+s)^2 ≤ _
  linarith only [mul_le_mul_of_nonneg_left hsq hk]

theorem event_abs (h : Weights β l) (hp : Law p) (hc : Law c) (s : Finset I) :
    |(∑ i ∈ s, decode β l p c i) - (∑ i ∈ s, p i)| ≤ peak β l := by
  classical
  have upper (e : Finset I) := (event h hp hc e rfl).trans (envelope_le h (mass hp e).1)
  refine abs_le.mpr ⟨?_,upper s⟩
  linarith only [upper sᶜ, sum_compl_add_sum s (decode β l p c), sum_compl_add_sum s p,
    (normalized h hp hc).total, hp.total]

theorem arg_range (h : Weights β l) : 0 < arg β l ∧ arg β l < 1 := by
  have hs := sqrt_pos_of_pos (mul_pos h.beta h.partner)
  have hd := add_pos one_pos hs
  exact ⟨div_pos hs hd,(div_lt_one hd).mpr (by linarith)⟩

theorem maximum (h : Weights β l) : envelope β l (arg β l) = peak β l := by
  let s := √(β*l)
  have hs : s^2 = β*l := sq_sqrt (mul_pos h.beta h.partner).le
  let a := arg β l
  have hz : 0 < 1+s := by unfold s; positivity
  have he : (1+s)*a-s = 0 := sub_eq_zero.mpr (mul_div_cancel₀ s hz.ne')
  have eq : a+β*l*(1-a) = (1+s)^2*a*(1-a) := by
    rw [← hs]
    linarith only [congrArg (fun t : ℝ => t^2) he]
  rw [envelope, peak, div_eq_div_iff (denom_event h (arg_range h).1.le).ne'
    (pow_ne_zero 2 hz.ne')]
  change _ * (1+s)^2 = _ * (a+β*l*(1-a))
  rw [eq]
  unfold a
  ring

def binary (a : ℝ) (i : Bool) := if i then a else 1-a

theorem binary_law (h0 : 0 ≤ a) (h1 : a ≤ 1) : Law (binary a) := by
  constructor
  · intro i
    cases i
    · exact sub_nonneg.mpr h1
    · exact h0
  · rw [Fintype.sum_bool]
    simp [binary]

theorem binary_gain (h : Weights β l) (h0 : 0 < a) (h1 : a < 1) :
    decode β l (binary a) (binary 1) true - a = envelope β l a := by
  have hb := positive_denom h h0 zero_le_one
  have hz := Z_pos h (binary_law h0.le h1.le) (binary_law zero_le_one le_rfl)
  have he := denom_event h h0.le
  rw [decode, div_sub' hz.ne', envelope, div_eq_div_iff hz.ne' he.ne']
  simp only [Z, Fintype.sum_bool, binary, if_true, Bool.false_eq_true, if_false,
    sub_self, raw, bonus, mul_zero, zero_div, add_zero, mul_one]
  have hb' : 0 < (1-l)*a + β*l := by simpa using hb
  have eq := mul_div_cancel₀ (l*(1-β)*a) hb'.ne'
  linarith only [congrArg (fun t : ℝ => (1-a)*t) eq]

theorem attained (h : Weights β l) :
    ∃ p c : Bool → ℝ, Law p ∧ Law c ∧ (∀ i, 0 < p i) ∧
      decode β l p c true - p true = peak β l := by
  obtain ⟨lo,hi⟩ := arg_range h
  refine ⟨binary (arg β l), binary 1, binary_law lo.le hi.le, binary_law zero_le_one le_rfl,
    ?_, (binary_gain h lo hi).trans (maximum h)⟩
  intro i
  cases i
  · exact sub_pos.mpr hi
  · exact lo

def tv (q p : I → ℝ) := (∑ i, |q i - p i|)/2

theorem tv_upper (h : Weights β l) (hp : Law p) (hc : Law c) :
    tv (decode β l p c) p ≤ peak β l := by
  let q := decode β l p c
  let s := univ.filter (fun i => p i ≤ q i)
  have abs_id (i : I) : |q i - p i| =
      2*(if p i ≤ q i then q i - p i else 0) - (q i - p i) := by
    split
    · rename_i hle
      rw [abs_of_nonneg (sub_nonneg.mpr hle)]
      ring
    · rename_i hlt
      rw [abs_of_neg (sub_neg.mpr (lt_of_not_ge hlt))]
      ring
  have total : ∑ i, q i = 1 := (normalized h hp hc).total
  have id : tv q p = (∑ i ∈ s, q i) - (∑ i ∈ s, p i) := by
    simp only [tv, abs_id, sum_sub_distrib, ← mul_sum, ← sum_filter, hp.total, total, s]
    ring
  exact id.le.trans ((le_abs_self _).trans (event_abs h hp hc s))

theorem tv_attained (h : Weights β l) :
    ∃ p c : Bool → ℝ, Law p ∧ Law c ∧ (∀ i, 0 < p i) ∧
      tv (decode β l p c) p = peak β l := by
  obtain ⟨p,c,hp,hc,hpos,he⟩ := attained h
  refine ⟨p,c,hp,hc,hpos,le_antisymm (tv_upper h hp hc) ?_⟩
  have ht := (normalized h hp hc).total
  have pt := hp.total
  rw [Fintype.sum_bool] at pt ht
  rw [tv, Fintype.sum_bool]
  linarith only [he, ht, pt, le_abs_self (decode β l p c true - p true),
    neg_le_abs (decode β l p c false - p false)]

def mix (l x y : ℝ) := (1-l)*x + l*y
def slope (β l x y : ℝ) := β / x + (1-β)*(1-l)/mix l x y
def score (β l x y : ℝ) := β*log x + (1-β)*log (mix l x y)
def loss (β l : ℝ) (q c p : I → ℝ) := -∑ i, q i * score β l (p i) (c i)

theorem mix_pos (h : Weights β l) {x y : ℝ} (hx : 0 < x) (hy : 0 ≤ y) :
    0 < mix l x y :=
  add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr h.neural) hx) (mul_nonneg h.partner.le hy)

theorem inverse_slope (h : Weights β l) {x y : ℝ} (hx : 0 < x) (hy : 0 ≤ y) :
    raw β l x y * slope β l x y = 1 := by
  have hmix := mix_pos h hx hy
  have hd := positive_denom h hx hy
  rw [raw_ratio h hx hy, slope, div_mul_eq_mul_div, div_eq_one_iff_eq hd.ne']
  change x * mix l x y * _ = _
  rw [mul_add, mul_assoc x _ (_ / mix _ _ _), mul_div_cancel₀ _ hmix.ne',
    mul_comm x (mix l x y), mul_assoc _ x, mul_div_cancel₀ _ hx.ne']
  unfold mix
  ring

theorem log_bound {x z : ℝ} (hx : 0 < x) (hz : 0 < z) :
    log z - log x ≤ (z-x)/x := by
  rw [← log_div hz.ne' hx.ne', sub_div, div_self hx.ne']
  exact log_le_sub_one_of_pos (div_pos hz hx)

theorem score_upper (h : Weights β l) {x y z : ℝ}
    (hx : 0 < x) (hy : 0 ≤ y) (hz : 0 < z) :
    score β l z y - score β l x y ≤ slope β l x y * (z-x) := by
  have h₁ := mul_le_mul_of_nonneg_left (log_bound hx hz) h.beta.le
  have h₂ := mul_le_mul_of_nonneg_left (log_bound (mix_pos h hx hy) (mix_pos h hz hy))
    (sub_nonneg.mpr h.cap)
  rw [show mix l z y - mix l x y = (1-l)*(z-x) by unfold mix; ring] at h₂
  unfold score slope
  simp only [div_eq_mul_inv] at h₁ h₂ ⊢
  linarith only [h₁,h₂]

theorem minimizes (h : Weights β l) (hp : Law p) (hc : Law c) (hx : ∀ i, 0 < p i)
    {z : I → ℝ} (hz : Law z) (hzp : ∀ i, 0 < z i) :
    loss β l (decode β l p c) c p ≤ loss β l (decode β l p c) c z := by
  let q := decode β l p c
  have step (i : I) :
      q i * score β l (z i) (c i) - q i * score β l (p i) (c i) ≤
      (z i - p i) / Z β l p c := by
    rw [← mul_sub]
    refine (mul_le_mul_of_nonneg_left (score_upper h (hx i) (hc.nonneg i) (hzp i))
      ((normalized h hp hc).nonneg i)).trans_eq ?_
    rw [← mul_assoc, decode, div_mul_eq_mul_div, inverse_slope h (hx i) (hc.nonneg i),
      div_mul_eq_mul_div, one_mul]
  have sum := sum_le_sum (s := univ) (fun i _ => step i)
  simp only [sum_sub_distrib, div_eq_mul_inv, ← sum_mul, hz.total, hp.total] at sum
  unfold loss
  unfold q at sum
  linarith only [sum]

theorem strict_upper (h : Weights β l) {x y z : ℝ}
    (hx : 0 < x) (hy : 0 ≤ y) (hz : 0 < z) (hne : z ≠ x) :
    score β l z y - score β l x y < slope β l x y * (z-x) := by
  have hlog : log z - log x < (z-x)/x := by
    rw [← log_div hz.ne' hx.ne', sub_div, div_self hx.ne']
    exact log_lt_sub_one_of_pos (div_pos hz hx) (mt (div_eq_one_iff_eq hx.ne').mp hne)
  have h₁ := mul_lt_mul_of_pos_left hlog h.beta
  have h₂ := mul_le_mul_of_nonneg_left (log_bound (mix_pos h hx hy) (mix_pos h hz hy))
    (sub_nonneg.mpr h.cap)
  rw [show mix l z y - mix l x y = (1-l)*(z-x) by unfold mix; ring] at h₂
  unfold score slope
  simp only [div_eq_mul_inv] at h₁ h₂ ⊢
  linarith only [h₁,h₂]

theorem strict_minimum (h : Weights β l) (hp : Law p) (hc : Law c) (hx : ∀ i, 0 < p i)
    {z : I → ℝ} (hz : Law z) (hzp : ∀ i, 0 < z i) (hne : z ≠ p) :
    loss β l (decode β l p c) c p < loss β l (decode β l p c) c z := by
  let q := decode β l p c
  obtain ⟨i,hi⟩ := Function.ne_iff.mp hne
  have pos : 0 < q i := div_pos (add_pos_of_pos_of_nonneg (hx i)
    (ge_zero h (hp.nonneg i) (hc.nonneg i))) (Z_pos h hp hc)
  have strict := mul_lt_mul_of_pos_left (strict_upper h (hx i) (hc.nonneg i) (hzp i) hi) pos
  have ub (k : I) (_ : k ∈ univ) :=
    mul_le_mul_of_nonneg_left (score_upper h (hx k) (hc.nonneg k) (hzp k))
      ((normalized h hp hc).nonneg k)
  have sum := sum_lt_sum ub ⟨i,mem_univ _,strict⟩
  have eq (j : I) : decode β l p c j *
      (slope β l (p j) (c j) * (z j - p j)) = (z j-p j)/Z β l p c := by
    rw [← mul_assoc, decode, div_mul_eq_mul_div, inverse_slope h (hx j) (hc.nonneg j),
      div_mul_eq_mul_div, one_mul]
  simp only [eq] at sum
  simp only [div_eq_mul_inv, ← sum_mul, mul_sub, sum_sub_distrib, hp.total, hz.total] at sum
  unfold loss
  linarith only [sum]

theorem stationary (h : Weights β l) (hp : Law p) (hc : Law c) (hx : ∀ i, 0 < p i)
    {q : I → ℝ} (hq : Law q) {k : ℝ}
    (hk : ∀ i, q i * slope β l (p i) (c i) = k) :
    q = decode β l p c := by
  have eq (i : I) : q i = raw β l (p i) (c i) * k := by
    rw [← hk i, mul_left_comm, inverse_slope h (hx i) (hc.nonneg i), mul_one]
  have total : Z β l p c * k = 1 := by
    rw [Z, sum_mul]
    simpa only [← eq] using hq.total
  funext i
  rw [decode, eq_div_iff (Z_pos h hp hc).ne', eq i, mul_assoc, mul_comm k, total, mul_one]

end
end AnchorWeights

#print axioms AnchorWeights.positive_denom
#print axioms AnchorWeights.raw_ratio
#print axioms AnchorWeights.ge_zero
#print axioms AnchorWeights.Z_pos
#print axioms AnchorWeights.normalized
#print axioms AnchorWeights.mass
#print axioms AnchorWeights.tangent
#print axioms AnchorWeights.inside
#print axioms AnchorWeights.denom_event
#print axioms AnchorWeights.event
#print axioms AnchorWeights.envelope_le
#print axioms AnchorWeights.event_abs
#print axioms AnchorWeights.arg_range
#print axioms AnchorWeights.maximum
#print axioms AnchorWeights.binary_law
#print axioms AnchorWeights.binary_gain
#print axioms AnchorWeights.attained
#print axioms AnchorWeights.tv_upper
#print axioms AnchorWeights.tv_attained
#print axioms AnchorWeights.mix_pos
#print axioms AnchorWeights.inverse_slope
#print axioms AnchorWeights.log_bound
#print axioms AnchorWeights.score_upper
#print axioms AnchorWeights.minimizes
#print axioms AnchorWeights.strict_upper
#print axioms AnchorWeights.strict_minimum
#print axioms AnchorWeights.stationary
