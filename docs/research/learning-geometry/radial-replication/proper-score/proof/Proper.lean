import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Proper scoring by applying the same fixed channel to the forecast and label. -/
namespace Proper
noncomputable section
open Real

variable {I : Type*} [Fintype I]

structure Law (p : I → ℝ) : Prop where
  nonneg : ∀ i, 0 ≤ p i
  total : ∑ i, p i = 1

def uniform (I : Type*) [Fintype I] (_ : I) : ℝ := (Fintype.card I : ℝ)⁻¹
theorem uniform_valid [Nonempty I] : Law (uniform I) ∧ ∀ i, 0 < uniform I i := by
  have h : (0:ℝ) < Fintype.card I := by exact_mod_cast Fintype.card_pos
  refine ⟨⟨fun _ => (inv_pos.mpr h).le, ?_⟩, fun _ => inv_pos.mpr h⟩
  simp [uniform, h.ne']

def mix (p c : I → ℝ) (i : I) := (p i+c i)/2
def term (a b : ℝ) := a*(log a-log b)
def kl (q p : I → ℝ) := ∑ i, term (q i) (p i)
def ce (q p : I → ℝ) := ∑ i, -(q i*log (p i))
def covered (q p : I → ℝ) := ∀ i, 0 < q i → 0 < p i

/-- One half ordinary label and one half fixed label distribution, scored on mix p c. -/
def score (p c : I → ℝ) (y : I) := (-log (mix p c y)+ce c (mix p c))/2
def risk (q p c : I → ℝ) := ∑ y, q y * score p c y

variable {p q c : I → ℝ}

theorem sum_half (f : I → ℝ) : (∑ i, f i)/2 = ∑ i, f i/2 := by
  simp only [div_eq_mul_inv, Finset.sum_mul]

theorem score_label [DecidableEq I] (p c : I → ℝ) (y : I) :
    score p c y = ce (mix (fun i => if i = y then 1 else 0) c) (mix p c) := by
  unfold score ce
  rw [show (∑ i, -(mix (fun j => if j = y then 1 else 0) c i * log (mix p c i))) =
      ∑ i, ((if i = y then -log (mix p c i) else 0) + -(c i*log (mix p c i)))/2 from by
        apply Finset.sum_congr rfl
        intro i _
        by_cases h : i = y <;> simp only [mix, h, ↓reduceIte] <;> ring]
  rw [← sum_half, Finset.sum_add_distrib]
  simp

theorem expectation (hq : Law q) (p c : I → ℝ) :
    risk q p c = ce (mix q c) (mix p c) := by
  unfold risk score
  simp only [← mul_div_assoc, mul_add, mul_neg, ← sum_half, ← Finset.sum_mul,
    Finset.sum_add_distrib, hq.total, one_mul]
  unfold ce
  rw [← Finset.sum_add_distrib, sum_half]
  apply Finset.sum_congr rfl
  intro i _
  unfold mix
  ring

theorem excess (q p : I → ℝ) : ce q p - ce q q = kl q p := by
  unfold ce kl term
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem risk_excess (hq : Law q) (p c : I → ℝ) :
    risk q p c - risk q q c = kl (mix q c) (mix p c) := by
  rw [expectation hq, expectation hq, excess]

theorem mix_law (hp : Law p) (hc : Law c) : Law (mix p c) := by
  refine ⟨fun i => div_nonneg (add_nonneg (hp.nonneg i) (hc.nonneg i)) (by norm_num), ?_⟩
  simp only [mix, div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib, hp.total, hc.total]
  norm_num

theorem tangent {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hne : a ≠ b) :
    a - b < term a b := by
  have ne : b/a ≠ 1 := fun h => hne ((div_eq_one_iff_eq ha.ne').mp h).symm
  have h := log_lt_sub_one_of_pos (div_pos hb ha) ne
  rw [log_div hb.ne' ha.ne'] at h
  have h' := mul_lt_mul_of_pos_left h ha
  rw [mul_sub a (b/a), mul_div_cancel₀ _ ha.ne'] at h'
  unfold term
  linarith

theorem mix_positive (hq : Law q) (hp : Law p) (hc : Law c) (pos : ∀ i, 0 < c i)
    (ne : q ≠ p) : 0 < kl (mix q c) (mix p c) := by
  have strict (i : I) (h : q i ≠ p i) :
      mix q c i - mix p c i < term (mix q c i) (mix p c i) :=
    tangent (half_pos (add_pos_of_nonneg_of_pos (hq.nonneg i) (pos i)))
      (half_pos (add_pos_of_nonneg_of_pos (hp.nonneg i) (pos i)))
      (fun e => h (by unfold mix at e; linarith))
  calc
    0 = ∑ i, (mix q c i - mix p c i) := by
      rw [Finset.sum_sub_distrib, (mix_law hq hc).total, (mix_law hp hc).total, sub_self]
    _ < _ := by
      apply Finset.sum_lt_sum
      · intro i _
        by_cases h : q i = p i
        · simp [mix, term, h]
        · exact (strict i h).le
      · obtain ⟨i, hi⟩ := Function.ne_iff.mp ne
        exact ⟨i, Finset.mem_univ i, strict i hi⟩

theorem strict_proper (hq : Law q) (hp : Law p) (hc : Law c) (pos : ∀ i, 0 < c i)
    (ne : q ≠ p) : risk q q c < risk q p c := by
  apply sub_pos.mp
  rw [risk_excess hq]
  exact mix_positive hq hp hc pos ne

theorem supporting {a b t : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (cov : 0 < a → 0 < b) (ht : 0 < t) :
    a * log t ≤ term a b + (b*t-a) := by
  rcases ha.eq_or_lt with h|h
  · rw [← h, term, zero_mul, zero_mul, sub_zero, zero_add]
    exact mul_nonneg hb ht.le
  have hbt := mul_pos (cov h) ht
  have bound : a-b*t ≤ term a (b*t) := by
    by_cases he : a=b*t
    · simp [term, he]
    exact (tangent h hbt he).le
  unfold term at *
  rw [log_mul (cov h).ne' ht.ne'] at bound
  linarith

theorem strict_contraction {a b u : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hu : 0 < u)
    (cov : 0 < a → 0 < b) (ne : a ≠ b) :
    term ((a+u)/2) ((b+u)/2) < term a b/2 := by
  have x := half_pos (add_pos_of_nonneg_of_pos ha hu)
  have y := half_pos (add_pos_of_nonneg_of_pos hb hu)
  let t := ((a+u)/2)/((b+u)/2)
  have ht : 0 < t := div_pos x y
  have ht1 : t ≠ 1 := fun h => ne (by
    have he := (div_eq_one_iff_eq y.ne').mp h
    linarith)
  have hx := supporting ha hb cov ht
  have hy := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos ht ht1) hu
  have heq : t * ((b+u)/2) = (a+u)/2 := div_mul_cancel₀ _ y.ne'
  rw [term, ← log_div x.ne' y.ne']
  change (a+u)/2 * log t < _
  linarith

theorem anchored (hq : Law q) (hp : Law p) (hc : Law c) (pos : ∀ i, 0 < c i)
    (cov : covered q p) (ne : q ≠ p) :
    let d := kl q p
    let r := risk q p c - risk q q c
    0 < r ∧ r < d/2 ∧ d/2 < (d+r)/2 ∧ (d+r)/2 < 3*d/4 := by
  dsimp only
  rw [risk_excess hq]
  have lo := mix_positive hq hp hc pos ne
  have hi : kl (mix q c) (mix p c) < kl q p / 2 := by
    unfold kl mix
    rw [sum_half]
    apply Finset.sum_lt_sum
    · intro i _
      by_cases h : q i = p i
      · simp [term, h]
      exact (strict_contraction (hq.nonneg i) (hp.nonneg i) (pos i) (cov i) h).le
    · obtain ⟨i, hi⟩ := Function.ne_iff.mp ne
      exact ⟨i, Finset.mem_univ i,
        strict_contraction (hq.nonneg i) (hp.nonneg i) (pos i) (cov i) hi⟩
  exact ⟨lo, hi, by linarith, by linarith⟩

/-- If a different report z makes the mixture exactly q, the raw mixture score prefers z. -/
theorem raw_prefers_distortion {z : I → ℝ} (hz : Law z) (hq : Law q) (hc : Law c)
    (pos : ∀ i, 0 < c i) (neq : z ≠ q) (exactFit : mix z c = q) :
    ce q (mix z c) < ce q (mix q c) ∧ risk q q c < risk q z c := by
  refine ⟨?_, strict_proper hq hz hc pos (Ne.symm neq)⟩
  have h := mix_positive hz hq hc pos neq
  rw [exactFit] at h
  rw [exactFit]
  apply sub_pos.mp
  rw [excess]
  exact h

def coin (x : ℝ) (i : Bool) := if i then x else 1-x

theorem coin_law {x : ℝ} (h : 0 ≤ x) (h' : x ≤ 1) : Law (coin x) := by
  constructor
  · intro i
    cases i <;> simp [coin,h,h']
  · simp [coin]

theorem witness :
    let q := coin (3/4)
    let z := coin 1
    let c := uniform Bool
    ce q (mix z c) < ce q (mix q c) ∧ risk q q c < risk q z c := by
  have valid := uniform_valid (I := Bool)
  apply raw_prefers_distortion (coin_law (by norm_num) (by norm_num))
    (coin_law (by norm_num) (by norm_num)) valid.1 valid.2
  · intro h
    have e := congrFun h true
    norm_num [coin] at e
  · funext i
    cases i <;> norm_num [mix,uniform,coin]

theorem positive_log {p : ℝ} (hp : 0 < p) : HasDerivAt log p⁻¹ p := by
  have he : HasDerivAt exp p (log p) := by
    simpa only [exp_log hp] using hasDerivAt_exp (log p)
  apply HasDerivAt.of_local_left_inverse (continuousAt_log hp.ne') he hp.ne'
  exact (lt_mem_nhds hp).mono (fun _ h => exp_log h)

def component (a u x : ℝ) := -((a+u)/2)*log ((x+u)/2)
def gradient (a u x : ℝ) := -((a+u)/2)/(x+u)

theorem component_deriv (a u x : ℝ) (h : 0 < x+u) :
    HasDerivAt (component a u) (gradient a u x) x := by
  have line := ((hasDerivAt_id' x).add_const u).div_const 2
  have e := ((positive_log (half_pos h)).comp x line).const_mul (-((a+u)/2))
  convert e using 1
  unfold gradient
  field_simp

theorem at_truth (a u : ℝ) (h : 0 < a+u) :
    gradient a u a = -1/2 ∧
    HasDerivAt (gradient a u) (1/(2*(a+u))) a := by
  constructor
  · unfold gradient
    field_simp
  · have e := (((hasDerivAt_id' a).add_const u).inv h.ne').const_mul (-((a+u)/2))
    unfold gradient
    simp only [div_eq_mul_inv]
    convert e using 1
    field_simp

theorem anchored_relative (a u : ℝ) (ha : 0 < a) (hu : 0 < u) :
    let r := a/(2*(a+u))
    1/(2*(a+u)) = r * (1/a) ∧ 0 < r ∧ r < 1/2 ∧
    1/2 < (1+r)/2 ∧ (1+r)/2 < 3/4 := by
  dsimp only
  have h := add_pos ha hu
  have lo : 0 < a/(2*(a+u)) := by positivity
  have hi : a/(2*(a+u)) < 1/2 := by
    rw [div_lt_iff₀ (by positivity)]
    linarith
  exact ⟨by field_simp, lo, hi, by linarith, by linarith⟩

def scaledAnchor (q p c : I → ℝ) := (ce q p + 2*risk q p c)/2

theorem protocol (hq : Law q) (hp : Law p) (hc : Law c) (pos : ∀ i, 0 < c i)
    (cov : covered q p) (ne : q ≠ p) :
    let d := kl q p
    let r := kl (mix q c) (mix p c)
    2*risk q p c - 2*risk q q c = 2*r ∧ 0 < 2*r ∧ 2*r < d ∧
    scaledAnchor q p c - scaledAnchor q q c = d/2 + r ∧
    d/2 < d/2+r ∧ d/2+r < d := by
  dsimp only
  have h := anchored hq hp hc pos cov ne
  dsimp only at h
  rw [risk_excess hq] at h
  unfold scaledAnchor
  have a := risk_excess hq p c
  have b := excess q p
  exact ⟨by linarith, by linarith [h.1], by linarith [h.2.1],
    by linarith, by linarith [h.1], by linarith [h.2.1]⟩

theorem protocol_curvature (a u : ℝ) (ha : 0 < a) (hu : 0 < u) :
    let r := a/(a+u)
    2 * (1/(2*(a+u))) = r * (1/a) ∧ 0 < r ∧ r < 1 ∧
    1/2 < (1+r)/2 ∧ (1+r)/2 < 1 := by
  dsimp only
  have h := add_pos ha hu
  have lo := div_pos ha h
  have hi : a/(a+u) < 1 := (div_lt_one h).mpr (by linarith)
  exact ⟨by field_simp, lo, hi, by linarith, by linarith⟩

end
end Proper
#print axioms Proper.protocol_curvature
#print axioms Proper.protocol
#print axioms Proper.uniform_valid
#print axioms Proper.sum_half
#print axioms Proper.score_label
#print axioms Proper.expectation
#print axioms Proper.excess
#print axioms Proper.risk_excess
#print axioms Proper.mix_law
#print axioms Proper.tangent
#print axioms Proper.mix_positive
#print axioms Proper.strict_proper
#print axioms Proper.supporting
#print axioms Proper.strict_contraction
#print axioms Proper.anchored
#print axioms Proper.raw_prefers_distortion
#print axioms Proper.coin_law
#print axioms Proper.witness
#print axioms Proper.positive_log
#print axioms Proper.component_deriv
#print axioms Proper.at_truth
#print axioms Proper.anchored_relative
