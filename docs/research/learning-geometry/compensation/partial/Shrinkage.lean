import Direction

noncomputable section
namespace Restore
open Set
variable (d : World)
variable {p t : ℝ}

def attenuation (p : ℝ) := (1-d.a)*p*(1-p)/(mix d p * (1-mix d p))

theorem attenuation_open (hp : p ∈ Ioo (0:ℝ) 1) :
    attenuation d p ∈ Ioo (0:ℝ) 1 := by
  have h := mix_open d hp
  have hp' := sub_pos.mpr hp.2
  have hu := sub_pos.mpr h.2
  have hs := sub_pos.mpr d.share.2
  have hd := mul_pos h.1 hu
  constructor
  · exact div_pos (mul_pos (mul_pos hs hp.1) hp') hd
  apply (div_lt_one hd).mpr
  have b : 0 < d.v*(1-d.v) + (1-d.a)*(p-d.v)^2 := by
    rcases d.bank.1.eq_or_lt with hv|hv
    · rw [← hv, sub_zero, zero_mul, zero_add, sub_zero]
      exact mul_pos hs (pow_pos hp.1 _)
    rcases d.bank.2.eq_or_lt with hv'|hv'
    · rw [hv', sub_self, mul_zero, zero_add]
      exact mul_pos hs (sq_pos_of_ne_zero (sub_ne_zero.mpr hp.2.ne))
    exact add_pos_of_pos_of_nonneg (mul_pos hv (sub_pos.mpr hv'))
      (mul_nonneg hs.le (sq_nonneg _))
  unfold mix
  linarith only [mul_pos d.share.1 b]

theorem balance (hp : p ∈ Ioo (0:ℝ) 1) (t : ℝ) :
    grad d t p * (p*(1-p)) =
      (t+(1-t)*attenuation d p*(1-d.a))*(p-d.q) -
      (1-t)*attenuation d p*d.a*(d.q-d.v) := by
  have hu := mul_pos hp.1 (sub_pos.mpr hp.2)
  have h : assisted d p * (p*(1-p)) = attenuation d p * (mix d p - d.q) := by
    rw [assisted, fraction d (mix_open d hp), attenuation]
    ring
  rw [grad, add_mul, mul_assoc, mul_assoc (1-t), h, fraction d hp, div_mul_cancel₀ _ hu.ne']
  unfold mix
  ring

theorem shrinkage (hp : p ∈ Ioo (0:ℝ) 1) (ht : t ∈ Ioo (0:ℝ) 1) (hz : grad d t p = 0) :
    ∃ k : ℝ, p - d.q = k*(d.q-d.v) ∧ 0 < k ∧
      k < (1-t)*d.a/(t+(1-t)*(1-d.a)) := by
  obtain ⟨hg,hgu⟩ := attenuation_open d hp
  have hs := sub_pos.mpr d.share.2
  have hw := sub_pos.mpr ht.2
  have h := balance d hp t
  rw [hz, zero_mul, eq_comm, sub_eq_zero] at h
  have den := add_pos ht.1 (mul_pos (mul_pos hw hg) hs)
  refine ⟨(1-t)*attenuation d p*d.a/(t+(1-t)*attenuation d p*(1-d.a)), ?_,
    div_pos (mul_pos (mul_pos hw hg) d.share.1) den, ?_⟩
  · rw [div_mul_eq_mul_div, eq_div_iff den.ne', mul_comm (p-d.q)]
    exact h
  · rw [div_lt_div_iff₀ den (add_pos ht.1 (mul_pos hw hs))]
    linarith only [mul_pos (mul_pos (mul_pos ht.1 hw) d.share.1) (sub_pos.mpr hgu)]

#print axioms attenuation_open
#print axioms balance
#print axioms shrinkage

end Restore
