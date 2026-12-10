import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace RankPreservingWrite

/-- With two keys, tilting their positive weights changes the scalar write
by a positive normalization times the tilt gap and value gap. -/
theorem write_delta (u v a b x y : ℝ)
    (hu : 0 < u) (hv : 0 < v) (ha : 0 < a) (hb : 0 < b) :
    (a*u*x + b*v*y)/(a*u + b*v) - (u*x + v*y)/(u+v) =
      (u*v*((a-b)*(x-y)))/((a*u + b*v)*(u+v)) := by
  have h₁ : a*u + b*v ≠ 0 := ne_of_gt (by positivity)
  have h₂ : u+v ≠ 0 := ne_of_gt (by positivity)
  field_simp; ring

/-- If the leading key keeps its rank but is relatively downweighted,
the write moves strictly away from its value in this coordinate. -/
theorem downweight_preserves_rank_but_decreases_write (u v a b x y : ℝ)
    (hu : 0 < u) (hv : 0 < v) (ha : 0 < a) (hb : 0 < b)
    (hTilt : a < b) (hValue : y < x) (hRank : b*v < a*u) :
    v < u ∧ (a*u*x + b*v*y)/(a*u + b*v) < (u*x + v*y)/(u+v) := by
  constructor
  · by_contra! h
    have h₁ := mul_le_mul_of_nonneg_left h ha.le
    have h₂ := mul_lt_mul_of_pos_right hTilt hv
    linarith
  · apply sub_neg.mp
    rw [write_delta u v a b x y hu hv ha hb]
    exact div_neg_of_neg_of_pos
      (mul_neg_of_pos_of_neg (mul_pos hu hv)
        (mul_neg_of_neg_of_pos (sub_neg.mpr hTilt) (sub_pos.mpr hValue)))
      (by positivity)

/-- Algebraic sharpness step of the full-row bound, with squared tilt
endpoints. Equality occurs when the mean tilt is their geometric mean. -/
theorem chord_envelope (r s t : ℝ) (hr : 0 < r) (hrs : r < s) (ht : 0 < t) :
    (t - r^2) * (s^2 - t) / (t * (s^2 - r^2)) ≤ (s - r) / (s + r) := by
  have hs : 0 < s := hr.trans hrs
  have hsum : 0 < s + r := add_pos hs hr
  have hgap : 0 < s^2 - r^2 := by
    nlinarith [mul_pos (sub_pos.mpr hrs) hsum]
  apply (div_le_div_iff₀ (mul_pos ht hgap) hsum).2
  have h := mul_nonneg (sq_nonneg (t - r*s)) hsum.le
  calc
    (t - r^2) * (s^2 - t) * (s + r)
        ≤ (t - r^2) * (s^2 - t) * (s + r) + (t - r*s)^2 * (s + r) := by
          linarith
    _ = (s - r) * (t * (s^2 - r^2)) := by ring

/-- The hinge is below the chord between the two tilt endpoints. -/
theorem hinge_le_chord (m M t a : ℝ) (hGap : m < M) (hm : m ≤ a)
    (hM : a ≤ M) (ht : t ≤ M) (hmt : m ≤ t) :
    max (a - t) 0 ≤ (a - m) * (M - t) / (M - m) := by
  apply max_le
  · apply (le_div_iff₀ (sub_pos.mpr hGap)).2
    nlinarith [mul_nonneg (sub_nonneg.mpr hM) (sub_nonneg.mpr hmt)]
  · exact div_nonneg (mul_nonneg (sub_nonneg.mpr hm) (sub_nonneg.mpr ht)) (sub_nonneg.mpr hGap.le)

/-- With both odds at least one, a positive log-odds step moves the
leading key most when the initial odds are one. -/
theorem binary_rank_envelope (r k : ℝ) (hr : 1 ≤ r) (hk : 1 ≤ k) :
    k*r/(1+k*r) - r/(1+r) ≤ (k-1)/(2*(1+k)) := by
  have hrp : 0 < r := by linarith
  have hkp : 0 < k := by linarith
  have hkr : 1 ≤ k*r := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hk) (sub_nonneg.mpr hr)]
  have h₁ : 0 < 1+k*r := by positivity
  have h₂ : 0 < 1+r := by positivity
  have h₃ : 0 < 2*(1+k) := by positivity
  rw [div_sub_div _ _ h₁.ne' h₂.ne']
  apply (div_le_div_iff₀ (mul_pos h₁ h₂) h₃).2
  have h := mul_nonneg (sub_nonneg.mpr hk)
    (mul_nonneg (sub_nonneg.mpr hr) (sub_nonneg.mpr hkr))
  calc
    (k*r*(1+r) - (1+k*r)*r) * (2*(1+k))
        ≤ (k*r*(1+r) - (1+k*r)*r) * (2*(1+k)) + (k-1)*((r-1)*(k*r-1)) := by
          linarith
    _ = (k-1)*((1+k*r)*(1+r)) := by ring

/-- Four strictly ranked keys attain TV one-third at odds multiplier four.
The singleton is tilted by one and the other keys by four. -/
theorem four_key_rank_fixture :
    let p₀ : ℝ := 2/3
    let p₁ : ℝ := 1/8
    let p₂ : ℝ := 1/9
    let p₃ : ℝ := 7/72
    let z := p₀ + 4*(p₁+p₂+p₃)
    let q₀ := p₀/z
    let q₁ := 4*p₁/z
    let q₂ := 4*p₂/z
    let q₃ := 4*p₃/z
    p₀+p₁+p₂+p₃=1 ∧ q₀+q₁+q₂+q₃=1 ∧
      p₃<p₂ ∧ p₂<p₁ ∧ p₁<p₀ ∧ q₃<q₂ ∧ q₂<q₁ ∧ q₁<q₀ ∧
      (|q₀-p₀| + |q₁-p₁| + |q₂-p₂| + |q₃-p₃|)/2=1/3 := by
  norm_num [abs_of_nonneg, abs_of_nonpos, abs_sub_comm]

end RankPreservingWrite

#print axioms RankPreservingWrite.write_delta
#print axioms RankPreservingWrite.downweight_preserves_rank_but_decreases_write
#print axioms RankPreservingWrite.chord_envelope
#print axioms RankPreservingWrite.hinge_le_chord
#print axioms RankPreservingWrite.binary_rank_envelope
#print axioms RankPreservingWrite.four_key_rank_fixture
