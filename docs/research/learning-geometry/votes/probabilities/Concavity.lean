import Slope

noncomputable section
namespace Votes
open Finset
variable {I : Type} [Fintype I]

theorem strict_tangent (p : Base I) (v q : Law I) {a b : ℝ}
    (ha : 0 ≤ a) (hua : a < 1) (hb : 0 ≤ b) (hub : b < 1) (hne : b ≠ a)
    (k : I) (hk : 0 < q.v k) (hd : v.v k ≠ p.p k) :
    score p v q b - score p v q a < (b - a) * slope p v q a := by
  have hl (i : I) :
      q.v i * Real.log (mix p v b i / p.p i) - q.v i * Real.log (mix p v a i / p.p i) =
      q.v i * Real.log (mix p v b i / mix p v a i) := by
    rw [Real.log_div (mix_pos p v hb hub i).ne' (p.pos i).ne',
      Real.log_div (mix_pos p v ha hua i).ne' (p.pos i).ne',
      Real.log_div (mix_pos p v hb hub i).ne' (mix_pos p v ha hua i).ne']
    ring
  have hr (i : I) :
      (b - a) * (q.v i * ((v.v i - p.p i) / mix p v a i)) =
      q.v i * (mix p v b i / mix p v a i - 1) := by
    have hp := mix_pos p v ha hua i
    field_simp
    unfold mix
    ring
  simp only [score, gain, slope, ← sum_sub_distrib, mul_sum]
  apply sum_lt_sum
  · intro i _
    rw [hl, hr]
    exact mul_le_mul_of_nonneg_left
      (Real.log_le_sub_one_of_pos (div_pos (mix_pos p v hb hub i) (mix_pos p v ha hua i))) (q.nn i)
  · refine ⟨k, mem_univ _, ?_⟩
    rw [hl, hr]
    have he : mix p v b k ≠ mix p v a k := by
      intro h
      have hn := mul_ne_zero (sub_ne_zero.mpr hne) (sub_ne_zero.mpr hd)
      unfold mix at h
      apply hn
      linarith
    exact mul_lt_mul_of_pos_left
      (Real.log_lt_sub_one_of_pos (div_pos (mix_pos p v hb hub k) (mix_pos p v ha hua k))
        (mt (div_eq_one_iff_eq (mix_pos p v ha hua k).ne').mp he)) hk

theorem strict_concavity (p : Base I) (v q : Law I) {a b t : ℝ}
    (ha : 0 ≤ a) (hua : a < 1) (hb : 0 ≤ b) (hub : b < 1) (hne : b ≠ a)
    (ht : 0 < t) (hut : t < 1)
    (k : I) (hk : 0 < q.v k) (hd : v.v k ≠ p.p k) :
    (1 - t) * score p v q a + t * score p v q b < score p v q ((1 - t) * a + t * b) := by
  let c := (1 - t) * a + t * b
  have hs := sub_pos.mpr hut
  have hc : 0 ≤ c := add_nonneg (mul_nonneg hs.le ha) (mul_nonneg ht.le hb)
  have huc : c < 1 := by
    unfold c
    linarith [mul_lt_mul_of_pos_left hua hs, mul_lt_mul_of_pos_left hub ht]
  have hca : a ≠ c := by
    intro he
    apply mul_ne_zero ht.ne' (sub_ne_zero.mpr hne)
    unfold c at he
    linarith
  have hcb : b ≠ c := by
    intro he
    apply mul_ne_zero hs.ne' (sub_ne_zero.mpr hne)
    unfold c at he
    linarith
  have hl := mul_lt_mul_of_pos_left (strict_tangent p v q hc huc ha hua hca k hk hd) hs
  have hr := mul_lt_mul_of_pos_left (strict_tangent p v q hc huc hb hub hcb k hk hd) ht
  unfold c at hl hr
  linarith

theorem optimum (p : Base I) (v q : Law I) {a b : ℝ}
    (ha : 0 ≤ a) (hua : a < 1) (hb : 0 ≤ b) (hub : b < 1) (hne : b ≠ a)
    (k : I) (hk : 0 < q.v k) (hd : v.v k ≠ p.p k) (hs : slope p v q a = 0) :
    score p v q b < score p v q a := by
  have h := strict_tangent p v q ha hua hb hub hne k hk hd
  rw [hs, mul_zero] at h
  exact sub_neg.mp h

#print axioms strict_tangent
#print axioms strict_concavity
#print axioms optimum

end Votes
