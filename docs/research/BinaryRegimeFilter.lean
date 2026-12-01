import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.BinaryRegimeFilter

/-! A symmetric hidden binary state flips with probability `h`. The visible
symbol has likelihood `l` under state one and `1-l` under state zero. -/

def advance (h p : ℝ) : ℝ :=
  (1-h)*p+h*(1-p)

def evidenceMass (q l : ℝ) : ℝ :=
  q*l+(1-q)*(1-l)

noncomputable def update (q l : ℝ) : ℝ :=
  q*l/evidenceMass q l

theorem advance_centered (h p : ℝ) :
    advance h p - 1/2 = (1-2*h)*(p-1/2) := by
  unfold advance
  ring

theorem advance_interval {h p : ℝ}
    (hh : h ≤ 1/2) (hp : 0 ≤ p) (hp' : p ≤ 1) :
    h ≤ advance h p ∧ advance h p ≤ 1-h := by
  have scale : 0 ≤ 1-2*h := by linarith
  constructor
  · have hlo := mul_nonneg scale hp
    unfold advance
    nlinarith only [hlo]
  · have hhi := mul_nonneg scale (sub_nonneg.mpr hp')
    unfold advance
    nlinarith only [hhi]

theorem evidenceMass_pos {q l : ℝ}
    (hq : 0 ≤ q) (hq' : q ≤ 1) (hl : 0 < l) (hl' : l < 1) :
    0 < evidenceMass q l := by
  unfold evidenceMass
  by_cases zero : q = 0
  · subst q
    simpa using sub_pos.mpr hl'
  · have p : 0 < q*l := mul_pos (lt_of_le_of_ne hq (Ne.symm zero)) hl
    have r : 0 ≤ (1-q)*(1-l) := mul_nonneg (sub_nonneg.mpr hq') (sub_nonneg.mpr hl'.le)
    linarith

theorem one_sub_update {q l : ℝ} (denominator : evidenceMass q l ≠ 0) :
    1-update q l = (1-q)*(1-l)/evidenceMass q l := by
  unfold update
  field_simp [denominator]
  unfold evidenceMass
  ring

theorem posterior_odds {q l : ℝ}
    (hq : 0 < q) (hq' : q < 1) (hl : 0 < l) (hl' : l < 1) :
    update q l/(1-update q l) = (q/(1-q))*(l/(1-l)) := by
  have den := ne_of_gt (evidenceMass_pos hq.le hq'.le hl hl')
  rw [one_sub_update den]
  unfold update
  have hc : 1-q ≠ 0 := ne_of_gt (sub_pos.mpr hq')
  have hd : 1-l ≠ 0 := ne_of_gt (sub_pos.mpr hl')
  field_simp [den, hc, hd]

theorem update_difference {a b l : ℝ}
    (ha : evidenceMass a l ≠ 0) (hb : evidenceMass b l ≠ 0) :
    update b l - update a l =
      l*(1-l)*(b-a)/(evidenceMass a l*evidenceMass b l) := by
  unfold update
  field_simp [ha, hb]
  unfold evidenceMass
  ring

theorem update_monotone {a b l : ℝ}
    (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ 1) (hl : 0 < l) (hl' : l < 1) :
    update a l ≤ update b l := by
  have pa := evidenceMass_pos ha (hab.trans hb) hl hl'
  have pb := evidenceMass_pos (ha.trans hab) hb hl hl'
  apply sub_nonneg.mp
  rw [update_difference (ne_of_gt pa) (ne_of_gt pb)]
  exact div_nonneg
    (mul_nonneg (mul_nonneg hl.le (sub_nonneg.mpr hl'.le)) (sub_nonneg.mpr hab))
    (mul_nonneg pa.le pb.le)

theorem neutral_emission (q : ℝ) :
    update q (1/2) = q := by
  have h : evidenceMass q (1/2) = 1/2 := by
    unfold evidenceMass
    ring
  unfold update
  rw [h]
  ring

end KAM.BinaryRegimeFilter
