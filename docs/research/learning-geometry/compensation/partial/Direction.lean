import Interior

noncomputable section
namespace Restore
open Set
variable (d : World)
variable {p x t u : ℝ}

theorem negative {a b : ℝ} (h : 0 < a) : a*b < 0 ↔ b < 0 := by
  rw [← neg_pos, ← mul_neg, mul_pos_iff_of_pos_left h, neg_pos]

theorem ordinary : slope d d.q = 0 := by
  rw [fraction d d.target, sub_self, zero_div]

theorem corrected (hm : mix d x = d.q) : grad d 0 x = 0 := by
  simp [grad, assisted, hm, ordinary]

theorem calibrated (hv : d.v = d.q) (t : ℝ) : grad d t d.q = 0 := by
  have h : mix d d.q = d.q := by unfold mix; rw [hv]; ring
  simp [grad, assisted, h, ordinary]

theorem bias (ht : t ∈ Ico (0:ℝ) 1) (hp : p ∈ Ioo (0:ℝ) 1)
    (hz : grad d t p = 0) :
    (p < d.q ↔ d.q < d.v) ∧ (d.q < p ↔ d.v < d.q) := by
  have h := increasing_grad d (show t ∈ Icc (0:ℝ) 1 from ⟨ht.1, ht.2.le⟩)
  have e : grad d t d.q = ((1-t)*(1-d.a))*slope d (mix d d.q) := by
    rw [grad, ordinary, assisted]
    ring
  have l := mul_pos (sub_pos.mpr ht.2) (sub_pos.mpr d.share.2)
  have f : mix d d.q - d.q = d.a * (d.v - d.q) := by unfold mix; ring
  have lt := (increasing_slope d).lt_iff_lt d.target (mix_open d d.target)
  have gt := (increasing_slope d).lt_iff_lt (mix_open d d.target) d.target
  rw [ordinary] at lt gt
  constructor
  · rw [← h.lt_iff_lt hp d.target, hz, e, mul_pos_iff_of_pos_left l, lt,
      ← sub_pos, f, mul_pos_iff_of_pos_left d.share.1, sub_pos]
  · rw [← h.lt_iff_lt d.target hp, hz, e, negative l, gt,
      ← sub_neg, f, negative d.share.1, sub_neg]

theorem restored (ht : t ∈ Icc (0:ℝ) 1) (hu : u ∈ Icc (0:ℝ) 1) (hu' : t < u)
    (hp : p ∈ Ioo (0:ℝ) 1) (hx : x ∈ Ioo (0:ℝ) 1)
    (hz : grad d t p = 0) (hxz : grad d u x = 0) :
    (p < x ↔ d.q < d.v) ∧ (x < p ↔ d.v < d.q) := by
  have lt := lt_of_lt_of_le hu' hu.2
  have h := increasing_grad d hu
  have e : (1-t)*grad d u p = (u-t)*slope d p := by
    have g := congrArg (fun z => (1-u)*z) hz
    dsimp only [grad] at g ⊢
    linarith only [g]
  have hl := (increasing_slope d).lt_iff_lt hp d.target
  have hg := (increasing_slope d).lt_iff_lt d.target hp
  rw [ordinary] at hl hg
  have B := bias d ⟨ht.1, lt⟩ hp hz
  constructor
  · rw [← h.lt_iff_lt hp hx, hxz, ← negative (sub_pos.mpr lt), e,
      negative (sub_pos.mpr hu'), hl, B.1]
  · rw [← h.lt_iff_lt hx hp, hxz, ← mul_pos_iff_of_pos_left (sub_pos.mpr lt), e,
      mul_pos_iff_of_pos_left (sub_pos.mpr hu'), hg, B.2]

theorem sandwich (ht : t ∈ Ioo (0:ℝ) 1) (hp : p ∈ Ioo (0:ℝ) 1)
    (hz : grad d t p = 0) (hx : x ∈ Ioo (0:ℝ) 1) (hm : mix d x = d.q) :
    (d.q < d.v → x < p ∧ p < d.q) ∧ (d.v < d.q → d.q < p ∧ p < x) := by
  have b := bias d ⟨ht.1.le, ht.2⟩ hp hz
  have m := restored d ⟨le_refl _, zero_le_one⟩ ⟨ht.1.le, ht.2.le⟩ ht.1 hx hp
    (corrected d hm) hz
  exact ⟨fun h => ⟨m.1.mpr h, b.1.mpr h⟩, fun h => ⟨b.2.mpr h, m.2.mpr h⟩⟩

def demo : World := ⟨11/20, 1, 3/20, by norm_num, by norm_num, by norm_num⟩

theorem at_half (t : ℝ) : grad demo t (1/2) = (10-33*t)/115 := by
  unfold grad assisted mix slope demo
  norm_num
  ring

theorem switch (ht : t ∈ Icc (0:ℝ) 1) (hp : p ∈ Ioo (0:ℝ) 1) (hz : grad demo t p = 0) :
    (p < 1/2 ↔ t < 10/33) ∧ (p = 1/2 ↔ t = 10/33) ∧ (1/2 < p ↔ 10/33 < t) := by
  have h := increasing_grad demo ht
  have hh : (1/2:ℝ) ∈ Ioo (0:ℝ) 1 := by norm_num
  rw [← h.lt_iff_lt hp hh, ← h.injOn.eq_iff hp hh, ← h.lt_iff_lt hh hp, hz, at_half]
  constructor
  · constructor <;> intro h1 <;> linarith
  constructor <;> constructor <;> intro h1 <;> linarith

#print axioms negative
#print axioms ordinary
#print axioms corrected
#print axioms calibrated
#print axioms bias
#print axioms restored
#print axioms sandwich
#print axioms at_half
#print axioms switch

end Restore
