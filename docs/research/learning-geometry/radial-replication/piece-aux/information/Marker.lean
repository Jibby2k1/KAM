import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Marker
noncomputable section
open Finset
def cross (p q : ℝ) := -p*Real.log q - (1-p)*Real.log (1-q)
def entropy (p : ℝ) := cross p p
def excess (x y : ℝ) := x*(Real.log x - Real.log y) + y - x

theorem endpoints (q : ℝ) :
    entropy 0 = 0 ∧ entropy 1 = 0 ∧ cross 0 q = -Real.log (1-q) ∧
    cross 1 q = -Real.log q := by simp [entropy,cross]

theorem strict {x y : ℝ} (hx : 0 ≤ x) (hy : 0 < y) (hne : x ≠ y) :
    0 < excess x y := by
  rcases hx.eq_or_lt with h|h
  · subst x
    simpa [excess] using hy
  have hn : y/x ≠ 1 := by
    intro he
    exact hne ((div_eq_iff h.ne').mp he |>.trans (one_mul x)).symm
  have hb := mul_lt_mul_of_pos_left (Real.log_lt_sub_one_of_pos (div_pos hy h) hn) h
  rw [Real.log_div hy.ne' h.ne',mul_sub x (y/x),mul_div_cancel₀ _ h.ne'] at hb
  unfold excess
  linarith

theorem local_gap {p q : ℝ} (hp : 0 ≤ p ∧ p ≤ 1) (hq : 0 < q ∧ q < 1) :
    0 ≤ cross p q - entropy p ∧ (cross p q - entropy p = 0 ↔ p = q) := by
  by_cases h : p = q
  · simp [h,entropy]
  have left := strict hp.1 hq.1 h
  have right := strict (sub_nonneg.mpr hp.2) (sub_pos.mpr hq.2)
    (show 1-p ≠ 1-q by intro e; apply h; linarith)
  have gt : 0 < cross p q - entropy p := by
    unfold excess at left right
    unfold entropy cross
    linarith
  exact ⟨gt.le, iff_of_false gt.ne' h⟩

structure Law (ι : Type) where
  S : Finset ι
  w : ι → ℝ
  p : ι → ℝ
  hw : ∀ i ∈ S, 0 ≤ w i
  unit : ∑ i ∈ S, w i = 1
  hp : ∀ i ∈ S, 0 ≤ p i ∧ p i ≤ 1

variable {ι : Type} (d : Law ι) (q : ι → ℝ)
def marginal := ∑ i ∈ d.S, d.w i * d.p i
def info := entropy (marginal d) - ∑ i ∈ d.S, d.w i * entropy (d.p i)
def gain := entropy (marginal d) - ∑ i ∈ d.S, d.w i * cross (d.p i) (q i)

theorem probability : 0 ≤ marginal d ∧ marginal d ≤ 1 := by
  refine ⟨sum_nonneg fun i hi => mul_nonneg (d.hw i hi) (d.hp i hi).1,?_⟩
  exact (sum_le_sum (s:=d.S) fun i hi =>
    mul_le_of_le_one_right (d.hw i hi) (d.hp i hi).2).trans_eq d.unit

theorem gap : info d - gain d q =
    ∑ i ∈ d.S, d.w i * (cross (d.p i) (q i) - entropy (d.p i)) := by
  unfold info gain
  simp only [mul_sub,sum_sub_distrib]
  ring

theorem probe (hq : ∀ i ∈ d.S, 0 < q i ∧ q i < 1) :
    gain d q ≤ info d ∧
    (gain d q = info d ↔ ∀ i ∈ d.S, 0 < d.w i → d.p i = q i) := by
  have nn (i : ι) (hi : i ∈ d.S) :
      0 ≤ d.w i * (cross (d.p i) (q i) - entropy (d.p i)) :=
    mul_nonneg (d.hw i hi) (local_gap (d.hp i hi) (hq i hi)).1
  constructor
  · rw [← sub_nonneg,gap]
    exact sum_nonneg nn
  · rw [eq_comm,← sub_eq_zero,gap,sum_eq_zero_iff_of_nonneg nn]
    constructor
    · intro h i hi hw
      exact (local_gap (d.hp i hi) (hq i hi)).2.mp
        ((mul_eq_zero.mp (h i hi)).resolve_left hw.ne')
    · intro h i hi
      rcases (d.hw i hi).eq_or_lt with he|he
      · rw [← he,zero_mul]
      · rw [(local_gap (d.hp i hi) (hq i hi)).2.mpr (h i hi he),mul_zero]

theorem deterministic (h : ∀ i ∈ d.S, d.p i = 0 ∨ d.p i = 1) :
    info d = entropy (marginal d) := by
  have hz : ∀ i ∈ d.S, d.w i * entropy (d.p i) = 0 := by
    intro i hi
    rcases h i hi with he|he <;> simp [he,entropy,cross]
  unfold info
  rw [sum_eq_zero hz,sub_zero]

theorem independent (b : ℝ) (h : ∀ i ∈ d.S, d.p i = b) :
    info d = 0 := by
  have avg (f : ℝ → ℝ) : ∑ i ∈ d.S, d.w i * f (d.p i) = f b := by
    calc
      _ = ∑ i ∈ d.S, d.w i * f b := sum_congr rfl fun i hi => by rw [h i hi]
      _ = f b := by rw [← sum_mul,d.unit,one_mul]
  have hm : marginal d = b := avg id
  unfold info
  rw [hm,avg entropy,sub_self]

end
end Marker
#print axioms Marker.endpoints
#print axioms Marker.strict
#print axioms Marker.local_gap
#print axioms Marker.probability
#print axioms Marker.gap
#print axioms Marker.probe
#print axioms Marker.deterministic
#print axioms Marker.independent
