import Density

noncomputable section
namespace Votes
variable {I : Type} [Fintype I]

def offset (p : Base I) (v : Law I) (a : ℝ) (i : I) :=
  Real.log (1 + a * v.v i / ((1 - a) * p.p i))

theorem anchored_log (p : Base I) (v : Law I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) (i : I) :
    offset p v a i = logRatio p (mix p v a) i - Real.log (1 - a) := by
  have hi := p.pos i
  have hs := sub_pos.mpr hu
  have he : 1 + a * v.v i / ((1 - a) * p.p i) = (mix p v a i / p.p i) / (1 - a) := by
    unfold mix
    field_simp
  rw [offset, he, Real.log_div (div_pos (mix_pos p v ha hu i) hi).ne' hs.ne', logRatio]

theorem offset_normalization (p : Base I) (v : Law I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) :
    normalizer p (offset p v a) = 1 / (1 - a) ∧
    tilt p (offset p v a) = mix p v a := by
  have hs := sub_pos.mpr hu
  apply scaled p _ _ _ (div_pos zero_lt_one hs) (mix_mass _ _ _)
  intro i
  have hi := p.pos i
  have hp := add_pos_of_pos_of_nonneg zero_lt_one
    (div_nonneg (mul_nonneg ha (v.nn i)) (mul_pos hs hi).le)
  rw [offset, Real.exp_log hp]
  unfold mix
  field_simp

/-- One unvoted coordinate fixes the common logit shift. -/
theorem anchor_iff (p : Base I) (v : Law I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1)
    (k : I) (hk : v.v k = 0) (b : ℝ) :
    tilt p (edit v b) = mix p v a ↔ ∀ i, b * v.v i = offset p v a i := by
  constructor
  · intro he
    obtain ⟨c, hc⟩ := (tilt_iff p _ _ (mix_pos p v ha hu) (mix_mass _ _ _)).mp he
    have hh := hc k
    rw [edit, hk, mul_zero, ← sub_add_cancel (logRatio p (mix p v a) k) (Real.log (1 - a)),
      ← anchored_log p v ha hu k] at hh
    simp only [offset, hk, mul_zero, zero_div, add_zero, Real.log_one, zero_add] at hh
    intro i
    rw [anchored_log p v ha hu]
    have hi := hc i
    unfold edit at hi
    linarith
  · intro h
    have he : edit v b = offset p v a := funext h
    rw [he]
    exact (offset_normalization _ _ ha hu).2

theorem required_norm (p : Base I) (v : Law I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1)
    (k : I) (hk : v.v k = 0) (b : ℝ) (he : tilt p (edit v b) = mix p v a) :
    normalizer p (edit v b) = 1 / (1 - a) := by
  have heq : edit v b = offset p v a := funext ((anchor_iff p v ha hu k hk b).mp he)
  rw [heq]
  exact (offset_normalization _ _ ha hu).1

theorem endpoint (p : Base I) (v : Law I) (k : I) (hk : v.v k = 0) (d : I → ℝ) :
    tilt p d ≠ mix p v 1 := by
  intro h
  have he := congrFun h k
  simp [mix, hk] at he
  exact (tilt_pos p d k).ne' he

#print axioms anchored_log
#print axioms offset_normalization
#print axioms anchor_iff
#print axioms required_norm
#print axioms endpoint

end Votes
