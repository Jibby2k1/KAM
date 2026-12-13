import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Token losses when two neural predictions share one count component. -/
namespace CountMix
noncomputable section
open Real

def blend (t c p : ℝ) := (1-t)*p + t*c
def loss (p : ℝ) := -log p
def saving (p q : ℝ) := loss p - loss q
def shifted (t c p q : ℝ) := saving (blend t c p) (blend t c q)

variable {t c p q : ℝ}

theorem blend_pos (ht : 0 ≤ t) (ht' : t < 1) (hc : 0 ≤ c) (hp : 0 < p) :
    0 < blend t c p :=
  add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr ht') hp) (mul_nonneg ht hc)

theorem log_ratio (hp : 0 < p) (hq : 0 < q) :
    saving p q = log (q/p) := by
  rw [log_div hq.ne' hp.ne', saving, loss, loss]
  ring

theorem sign (hp : 0 < p) (hq : 0 < q) :
    0 < saving p q ↔ p < q := by
  unfold saving loss
  rw [sub_pos, neg_lt_neg_iff, log_lt_log_iff hp hq]

theorem difference (t c p q : ℝ) : blend t c q - blend t c p = (1-t)*(q-p) := by
  unfold blend
  ring

theorem preserves_win (ht : 0 ≤ t) (ht' : t < 1) (hc : 0 ≤ c) (hp : 0 < p) (hq : 0 < q) :
    0 < shifted t c p q ↔ 0 < saving p q := by
  rw [shifted, sign (blend_pos ht ht' hc hp) (blend_pos ht ht' hc hq), sign hp hq,
      ← sub_pos, difference, ← mul_zero (1-t), mul_lt_mul_left (sub_pos.mpr ht'), sub_pos]

theorem preserves_tie (ht : 0 ≤ t) (ht' : t < 1) (hc : 0 ≤ c) (hp : 0 < p) (hq : 0 < q) :
    shifted t c p q = 0 ↔ p = q := by
  constructor
  · intro h
    rcases lt_trichotomy p q with lt | eq | gt
    · exact False.elim (((preserves_win ht ht' hc hp hq).mpr ((sign hp hq).mpr lt)).ne' h)
    · exact eq
    · have hgt := (preserves_win ht ht' hc hq hp).mpr ((sign hq hp).mpr gt)
      unfold shifted saving at *
      linarith
  · rintro rfl
    exact sub_self _

theorem contracts_win (ht : 0 < t) (ht' : t < 1) (hc : 0 < c) (hp : 0 < p) (h : p < q) :
    shifted t c p q < saving p q := by
  have hq := hp.trans h
  have bp := blend_pos ht.le ht' hc.le hp
  have bq := blend_pos ht.le ht' hc.le hq
  rw [shifted, log_ratio bp bq, log_ratio hp hq,
      log_lt_log_iff (div_pos bq bp) (div_pos hq hp), div_lt_div_iff₀ bp hp]
  unfold blend
  nlinarith only [mul_lt_mul_of_pos_left h (mul_pos ht hc)]

theorem strict_contraction (ht : 0 < t) (ht' : t < 1) (hc : 0 < c)
    (hp : 0 < p) (hq : 0 < q) (hne : p ≠ q) :
    |shifted t c p q| < |saving p q| := by
  have ordered {x y : ℝ} (hx : 0 < x) (h : x < y) :
      |shifted t c x y| < |saving x y| := by
    have hy := hx.trans h
    have win := (sign hx hy).mpr h
    rw [abs_of_pos win, abs_of_pos ((preserves_win ht.le ht' hc.le hx hy).mpr win)]
    exact contracts_win ht ht' hc hx h
  rcases lt_or_gt_of_ne hne with lt | gt
  · exact ordered hp lt
  · have reverse := ordered hq gt
    unfold shifted saving at *
    rw [abs_sub_comm, abs_sub_comm (loss p)]
    exact reverse

theorem all_count (c p q : ℝ) : shifted 1 c p q = 0 := by
  simp [shifted, blend, saving]

theorem zero_count (ht : t < 1) (hp : 0 < p) (hq : 0 < q) :
    shifted t 0 p q = saving p q := by
  have h := sub_pos.mpr ht
  simp [shifted, saving, loss, blend, log_mul h.ne' hp.ne', log_mul h.ne' hq.ne']

theorem paired_sign {p₁ p₂ q₁ q₂ : ℝ}
    (hp₁ : 0 < p₁) (hp₂ : 0 < p₂) (hq₁ : 0 < q₁) (hq₂ : 0 < q₂) :
    0 < saving p₁ q₁ + saving p₂ q₂ ↔ p₁*p₂ < q₁*q₂ := by
  have collapse : saving p₁ q₁ + saving p₂ q₂ = saving (p₁*p₂) (q₁*q₂) := by
    unfold saving loss
    rw [log_mul hp₁.ne' hp₂.ne', log_mul hq₁.ne' hq₂.ne']
    ring
  rw [collapse, sign (mul_pos hp₁ hp₂) (mul_pos hq₁ hq₂)]

theorem paired_criterion {p₁ p₂ q₁ q₂ c₁ c₂ : ℝ}
    (ht : 0 ≤ t) (ht' : t < 1) (hc₁ : 0 ≤ c₁) (hc₂ : 0 ≤ c₂)
    (hp₁ : 0 < p₁) (hp₂ : 0 < p₂) (hq₁ : 0 < q₁) (hq₂ : 0 < q₂) :
    0 < shifted t c₁ p₁ q₁ + shifted t c₂ p₂ q₂ ↔
      0 < (1-t)*(q₁*q₂ - p₁*p₂) + t*(c₁*(q₂-p₂) + c₂*(q₁-p₁)) := by
  rw [shifted, shifted, paired_sign (blend_pos ht ht' hc₁ hp₁) (blend_pos ht ht' hc₂ hp₂)
      (blend_pos ht ht' hc₁ hq₁) (blend_pos ht ht' hc₂ hq₂), ← sub_pos]
  have eq : blend t c₁ q₁ * blend t c₂ q₂ - blend t c₁ p₁ * blend t c₂ p₂ =
      (1-t) * ((1-t)*(q₁*q₂ - p₁*p₂) + t*(c₁*(q₂-p₂) + c₂*(q₁-p₁))) := by
    unfold blend
    ring
  rw [eq, ← mul_zero (1-t), mul_lt_mul_left (sub_pos.mpr ht'), mul_zero]

theorem reversal_threshold (ht : 0 ≤ t) (ht' : t < 1) :
    0 < shifted t (1/2) (9/10) (2/5) + shifted t (1/2) (3/20) (2/5) ↔ t < 1/6 := by
  rw [paired_criterion ht ht' (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num)]
  constructor <;> intro h <;> linarith

theorem reversal :
    0 < saving (9/10) (2/5) + saving (3/20) (2/5) ∧
    shifted (1/2) (1/2) (9/10) (2/5) + shifted (1/2) (1/2) (3/20) (2/5) < 0 := by
  constructor
  · rw [paired_sign (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
    norm_num
  · have loss' : 0 < shifted (1/2) (1/2) (2/5) (9/10) + shifted (1/2) (1/2) (2/5) (3/20) := by
      rw [paired_criterion (by norm_num) (by norm_num) (by norm_num) (by norm_num)
        (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
      norm_num
    unfold shifted saving at *
    linarith

/-- For equal weights the mixture loss is at most the mean component loss. -/
theorem half_loss (hp : 0 < p) (hc : 0 < c) :
    loss (blend (1/2) c p) ≤ (loss p + loss c)/2 := by
  have hm := blend_pos (t := 1/2) (by norm_num) (by norm_num) hc.le hp
  have prod : p*c ≤ blend (1/2) c p * blend (1/2) c p := by
    unfold blend
    nlinarith [sq_nonneg (p-c)]
  have bound := log_le_log (mul_pos hp hc) prod
  rw [log_mul hp.ne' hc.ne', log_mul hm.ne' hm.ne'] at bound
  unfold loss
  linarith

theorem half_average {I : Type*} [Fintype I] (p c : I → ℝ)
    (hp : ∀ i, 0 < p i) (hc : ∀ i, 0 < c i) :
    (∑ i, loss (blend (1/2) (c i) (p i))) / Fintype.card I ≤
    ((∑ i, loss (p i)) / Fintype.card I + (∑ i, loss (c i)) / Fintype.card I) / 2 := by
  have e : (∑ i, loss (blend (1/2) (c i) (p i))) ≤ ∑ i, (loss (p i) + loss (c i)) / 2 :=
    Finset.sum_le_sum (fun i _ => half_loss (hp i) (hc i))
  refine le_trans (div_le_div_of_nonneg_right e (Nat.cast_nonneg _)) (le_of_eq ?_)
  simp only [div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib]
  ring

/-- Stronger count support at the same positive mixture weight further attenuates a win. -/
theorem count_attenuation {d : ℝ} (ht : 0 < t) (ht' : t < 1)
    (hc : 0 ≤ c) (hd : c < d) (hp : 0 < p) (h : p < q) :
    shifted t d p q < shifted t c p q := by
  have hq := hp.trans h
  have cp := blend_pos ht.le ht' hc hp
  have cq := blend_pos ht.le ht' hc hq
  have dp := blend_pos ht.le ht' (hc.trans hd.le) hp
  have dq := blend_pos ht.le ht' (hc.trans hd.le) hq
  rw [shifted, shifted, log_ratio dp dq, log_ratio cp cq,
      log_lt_log_iff (div_pos dq dp) (div_pos cq cp), div_lt_div_iff₀ dp cp]
  unfold blend
  nlinarith only [mul_pos (mul_pos ht (sub_pos.mpr ht')) (mul_pos (sub_pos.mpr hd) (sub_pos.mpr h))]

end
end CountMix
#print axioms CountMix.blend_pos
#print axioms CountMix.log_ratio
#print axioms CountMix.sign
#print axioms CountMix.difference
#print axioms CountMix.preserves_win
#print axioms CountMix.preserves_tie
#print axioms CountMix.contracts_win
#print axioms CountMix.strict_contraction
#print axioms CountMix.all_count
#print axioms CountMix.zero_count
#print axioms CountMix.paired_sign
#print axioms CountMix.paired_criterion
#print axioms CountMix.reversal_threshold
#print axioms CountMix.reversal
#print axioms CountMix.half_loss
#print axioms CountMix.half_average
#print axioms CountMix.count_attenuation
