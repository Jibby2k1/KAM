import Reader

noncomputable section
namespace Restore
open Set
variable (d : World)
variable {x p t : ℝ}

theorem bounds (hp : p ∈ Ioo (0:ℝ) 1) :
    -(d.q / p) ≤ assisted d p ∧ assisted d p ≤ (1 - d.q) / (1 - p) := by
  have hs := sub_pos.mpr d.share.2
  have h := mix_open d hp
  have lu : (1-d.a)*(d.q / mix d p) ≤ d.q / p := by
    rw [← mul_div_assoc, div_le_div_iff₀ h.1 hp.1]
    linarith only [mul_le_mul_of_nonneg_left (mix_lower d p) d.target.1.le]
  have lv : (1-d.a)*((1-d.q) / (1-mix d p)) ≤ (1-d.q) / (1-p) := by
    rw [← mul_div_assoc, div_le_div_iff₀ (sub_pos.mpr h.2) (sub_pos.mpr hp.2)]
    linarith only [mul_le_mul_of_nonneg_left (mix_upper d p) (sub_nonneg.mpr d.target.2.le)]
  have up := mul_pos hs (div_pos (sub_pos.mpr d.target.2) (sub_pos.mpr h.2))
  have vp := mul_pos hs (div_pos d.target.1 h.1)
  unfold assisted slope
  constructor
  · linarith only [up, lu]
  · linarith only [vp, lv]

theorem bracketing (ht : t ∈ Ioc (0:ℝ) 1) :
    grad d t (t*d.q) ≤ 0 ∧ 0 ≤ grad d t (1-t*(1-d.q)) := by
  have u : t*d.q ≤ d.q := mul_le_of_le_one_left d.target.1.le ht.2
  have l : d.q ≤ 1 - t*(1-d.q) := by
    linarith [mul_le_of_le_one_left (sub_nonneg.mpr d.target.2.le) ht.2]
  have hl : t*d.q ∈ Ioo (0:ℝ) 1 := ⟨mul_pos ht.1 d.target.1, u.trans_lt d.target.2⟩
  have hu : 1-t*(1-d.q) ∈ Ioo (0:ℝ) 1 :=
    ⟨d.target.1.trans_le l, sub_lt_self _ (mul_pos ht.1 (sub_pos.mpr d.target.2))⟩
  constructor
  · have h := mul_le_mul_of_nonneg_left (bounds d hl).2 (sub_nonneg.mpr ht.2)
    have e : t * (d.q/(t*d.q)) = 1 := by rw [← mul_div_assoc, div_self hl.1.ne']
    have f : (1-d.q)/(1-t*d.q) ≤ 1 := (div_le_one (sub_pos.mpr hl.2)).mpr (by linarith)
    unfold grad slope
    linarith only [e, f, h]
  · have h := mul_le_mul_of_nonneg_left (bounds d hu).1 (sub_nonneg.mpr ht.2)
    have e : t * ((1-d.q)/(1-(1-t*(1-d.q)))) = 1 := by
      rw [← mul_div_assoc, sub_sub_cancel, div_self (mul_pos ht.1 (sub_pos.mpr d.target.2)).ne']
    have f : d.q/(1-t*(1-d.q)) ≤ 1 := (div_le_one hu.1).mpr l
    unfold grad slope
    linarith only [e, f, h]

theorem continuous_slope (hp : p ∈ Ioo (0:ℝ) 1) : ContinuousAt (slope d) p :=
  (continuousAt_const.div (continuousAt_const.sub continuousAt_id)
    (sub_pos.mpr hp.2).ne').sub (continuousAt_const.div continuousAt_id hp.1.ne')

theorem continuous_grad (t : ℝ) (hp : p ∈ Ioo (0:ℝ) 1) : ContinuousAt (grad d t) p := by
  have hc : ContinuousAt (mix d) p :=
    (continuousAt_const.mul continuousAt_id).add continuousAt_const
  exact (continuousAt_const.mul (continuous_slope d hp)).add
    (continuousAt_const.mul (continuousAt_const.mul
      ((continuous_slope d (mix_open d hp)).comp hc)))

theorem root (ht : t ∈ Ioc (0:ℝ) 1) :
    ∃ p ∈ Ioo (0:ℝ) 1, grad d t p = 0 := by
  have hlu : t*d.q ≤ 1-t*(1-d.q) := by linarith [ht.2]
  have hi : Icc (t*d.q) (1-t*(1-d.q)) ⊆ Ioo (0:ℝ) 1 := by
    intro p hp
    exact ⟨lt_of_lt_of_le (mul_pos ht.1 d.target.1) hp.1,
      lt_of_le_of_lt hp.2 (sub_lt_self _ (mul_pos ht.1 (sub_pos.mpr d.target.2)))⟩
  have hc : ContinuousOn (grad d t) (Icc (t*d.q) (1-t*(1-d.q))) :=
    fun _ h => (continuous_grad d t (hi h)).continuousWithinAt
  obtain ⟨p,hp,hg⟩ := intermediate_value_Icc hlu hc (bracketing d ht)
  exact ⟨p,hi hp,hg⟩

theorem unique (ht : t ∈ Ioc (0:ℝ) 1) :
    ∃! p, p ∈ Ioo (0:ℝ) 1 ∧ ∀ x ∈ Ioo (0:ℝ) 1, x ≠ p → risk d t p < risk d t x := by
  obtain ⟨p,hp,hg⟩ := root d ht
  have hb : t ∈ Icc (0:ℝ) 1 := ⟨ht.1.le,ht.2⟩
  refine ⟨p, ⟨hp, fun _ hx hne => minimum d hb hp hg hx hne⟩, ?_⟩
  intro x hx
  by_contra h
  exact (minimum d hb hp hg hx.1 h).not_ge (hx.2 p hp (Ne.symm h)).le

#print axioms bounds
#print axioms bracketing
#print axioms continuous_slope
#print axioms continuous_grad
#print axioms root
#print axioms unique

end Restore
