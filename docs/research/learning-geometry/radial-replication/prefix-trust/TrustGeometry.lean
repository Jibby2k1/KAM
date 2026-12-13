import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace TrustGeometry
open Finset

def mix (a c w : ℝ) := (1-w)*a + w*c
def gain (a c w : ℝ) := Real.log (mix a c w) - Real.log a
def post (a c w : ℝ) := w*c / mix a c w
def slope (a c w : ℝ) := (c-a) / mix a c w

variable {a c w v t : ℝ}

theorem pos (ha : 0 < a) (hc : 0 < c) (hw : w ∈ Set.Icc (0:ℝ) 1) :
    0 < mix a c w := by
  unfold mix
  rcases hw.1.eq_or_lt with h | h
  · simp [← h, ha]
  exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr hw.2) ha.le) (mul_pos h hc)

theorem shift (ha : 0 < a) (hc : 0 < c) (hw : w ∈ Set.Icc (0:ℝ) 1) :
    post a c w - w = w*(1-w)*slope a c w := by
  have h := (pos ha hc hw).ne'
  unfold post slope
  field_simp
  unfold mix
  ring

theorem tangent (ha : 0 < a) (hc : 0 < c) (hw : w ∈ Set.Icc (0:ℝ) 1)
    (hv : v ∈ Set.Icc (0:ℝ) 1) :
    gain a c v - gain a c w ≤ (v-w)*slope a c w ∧
    (a ≠ c → v ≠ w → gain a c v - gain a c w < (v-w)*slope a c w) := by
  have hx := pos ha hc hv
  have hy := pos ha hc hw
  have e : (v-w)*slope a c w = mix a c v / mix a c w - 1 := by
    unfold slope
    have h := hy.ne'
    field_simp
    unfold mix
    ring
  rw [gain, gain, sub_sub_sub_cancel_right, ← Real.log_div hx.ne' hy.ne', e]
  refine ⟨Real.log_le_sub_one_of_pos (div_pos hx hy), fun hac hvw =>
    Real.log_lt_sub_one_of_pos (div_pos hx hy) ?_⟩
  intro h
  have he := (div_eq_one_iff_eq hy.ne').mp h
  apply mul_ne_zero (sub_ne_zero.mpr hvw) (sub_ne_zero.mpr hac)
  unfold mix at he
  linarith only [he]

theorem concavity (ha : 0 < a) (hc : 0 < c) (hw : w ∈ Set.Icc (0:ℝ) 1)
    (hv : v ∈ Set.Icc (0:ℝ) 1) (ht : t ∈ Set.Icc (0:ℝ) 1) :
    mix (gain a c w) (gain a c v) t ≤ gain a c (mix w v t) ∧
    (a ≠ c → w ≠ v → 0 < t → t < 1 →
      mix (gain a c w) (gain a c v) t < gain a c (mix w v t)) := by
  have h := sub_nonneg.mpr ht.2
  have hm : mix w v t ∈ Set.Icc (0:ℝ) 1 := by
    unfold mix
    exact ⟨add_nonneg (mul_nonneg h hw.1) (mul_nonneg ht.1 hv.1),
      by nlinarith only [mul_le_mul_of_nonneg_left hw.2 h, mul_le_mul_of_nonneg_left hv.2 ht.1]⟩
  have x := tangent ha hc hm hw
  have y := mul_le_mul_of_nonneg_left (tangent ha hc hm hv).1 ht.1
  have z : (1-t)*((w-mix w v t)*slope a c (mix w v t)) +
      t*((v-mix w v t)*slope a c (mix w v t)) = 0 := by unfold mix; ring
  unfold mix at *
  constructor
  · linarith only [mul_le_mul_of_nonneg_left x.1 h, y, z]
  intro hac hwv ht₀ ht₁
  have he : w ≠ (1-t)*w + t*v := by
    intro eq
    apply mul_ne_zero ht₀.ne' (sub_ne_zero.mpr hwv)
    linarith only [eq]
  linarith only [mul_lt_mul_of_pos_left (x.2 hac he) (sub_pos.mpr ht₁), y, z]

def avg (A C p : ℕ → ℝ) (n : ℕ) (w : ℝ) :=
  ∑ i ∈ range n, p i * gain (A i) (C i) w

theorem expected (A C p : ℕ → ℝ) (n : ℕ)
    (ha : ∀ i, 0 < A i) (hc : ∀ i, 0 < C i) (hp : ∀ i, 0 ≤ p i)
    (hw : w ∈ Set.Icc (0:ℝ) 1) (hv : v ∈ Set.Icc (0:ℝ) 1) (ht : t ∈ Set.Icc (0:ℝ) 1) :
    mix (avg A C p n w) (avg A C p n v) t ≤ avg A C p n (mix w v t) ∧
    ((∃ i < n, 0 < p i ∧ A i ≠ C i) → w ≠ v → 0 < t → t < 1 →
      mix (avg A C p n w) (avg A C p n v) t < avg A C p n (mix w v t)) := by
  have he : mix (avg A C p n w) (avg A C p n v) t =
      ∑ i ∈ range n, p i * mix (gain (A i) (C i) w) (gain (A i) (C i) v) t := by
    unfold mix avg
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl (fun i _ => by ring)
  rw [he, avg]
  have h i := concavity (ha i) (hc i) hw hv ht
  have hle i := mul_le_mul_of_nonneg_left (h i).1 (hp i)
  refine ⟨sum_le_sum (fun i _ => hle i), ?_⟩
  rintro ⟨i, hi, hpi, hne⟩ hwv ht₀ ht₁
  exact sum_lt_sum (fun j _ => hle j)
    ⟨i, mem_range.mpr hi, mul_lt_mul_of_pos_left ((h i).2 hne hwv ht₀ ht₁) hpi⟩

theorem optimal (A C : ℕ → ℝ) (n : ℕ)
    (ha : ∀ i, 0 < A i) (hc : ∀ i, 0 < C i) (hw : w ∈ Set.Ioo (0:ℝ) 1)
    (fixed : ∑ i ∈ range n, post (A i) (C i) w = (n:ℝ)*w)
    (hv : v ∈ Set.Icc (0:ℝ) 1) :
    ∑ i ∈ range n, gain (A i) (C i) v ≤ ∑ i ∈ range n, gain (A i) (C i) w := by
  have hw' : w ∈ Set.Icc (0:ℝ) 1 := ⟨hw.1.le, hw.2.le⟩
  have hs : ∑ i ∈ range n, slope (A i) (C i) w = 0 := by
    apply (mul_eq_zero.mp (show w*(1-w)*(∑ i ∈ range n, slope (A i) (C i) w) = 0 from ?_)).resolve_left
      (mul_pos hw.1 (sub_pos.mpr hw.2)).ne'
    rw [mul_sum]
    simp only [← shift (ha _) (hc _) hw', sum_sub_distrib, fixed, sum_const, card_range,
      nsmul_eq_mul, sub_self]
  have h := sum_le_sum (s := range n) (fun i _ => (tangent (ha i) (hc i) hw' hv).1)
  rw [sum_sub_distrib, ← mul_sum, hs, mul_zero] at h
  exact sub_nonpos.mp h

end TrustGeometry
end

#print axioms TrustGeometry.pos
#print axioms TrustGeometry.shift
#print axioms TrustGeometry.tangent
#print axioms TrustGeometry.concavity
#print axioms TrustGeometry.optimal
#print axioms TrustGeometry.expected
