import Curvature

noncomputable section
namespace Gain
open Finset
variable {I : Type} [Fintype I]

def moment (w q z h : I → ℝ) := ∑ i, w i * (q i - prob (z i)) * h i
def power (w h : I → ℝ) := ∑ i, w i * h i ^ 2
def penalty (w z h : I → ℝ) (t : ℝ) :=
  ∑ i, w i * kl (prob (z i)) (prob (z i + t * h i))
def loss (w q z : I → ℝ) := ∑ i, w i * ce (q i) (prob (z i))
def saving (w q z h : I → ℝ) (t : ℝ) :=
  loss w q z - loss w q (fun i => z i + t * h i)

theorem saving_zero (w q z h : I → ℝ) : saving w q z h 0 = 0 := by
  simp [saving]

theorem exact_saving (w q z h : I → ℝ) (t : ℝ) :
    saving w q z h t = t * moment w q z h - penalty w z h t := by
  simp only [saving, loss, moment, penalty, mul_sum, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  rw [ce_formula, ce_formula, kl_as_remainder]
  ring

theorem power_nonnegative (w h : I → ℝ) (hw : ∀ i, 0 ≤ w i) : 0 ≤ power w h :=
  sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)

theorem power_zero (w h : I → ℝ) (hw : ∀ i, 0 ≤ w i) :
    power w h = 0 ↔ ∀ i, 0 < w i → h i = 0 := by
  rw [power, sum_eq_zero_iff_of_nonneg (fun i _ => mul_nonneg (hw i) (sq_nonneg _))]
  constructor
  · intro hh i hi
    exact sq_eq_zero_iff.mp ((mul_eq_zero.mp (hh i (mem_univ _))).resolve_left hi.ne')
  · intro hh i _
    rcases (hw i).eq_or_lt with he | he
    · rw [← he, zero_mul]
    rw [hh i he]
    ring

theorem penalty_bound (w z h : I → ℝ) (t : ℝ) (hw : ∀ i, 0 ≤ w i) :
    0 ≤ penalty w z h t ∧ penalty w z h t ≤ t ^ 2 * power w h / 8 := by
  constructor
  · exact sum_nonneg fun i _ => mul_nonneg (hw i) (kl_bound _ _).1
  · rw [penalty, power, div_eq_mul_inv, mul_sum, sum_mul]
    apply sum_le_sum
    intro i _
    apply (mul_le_mul_of_nonneg_left (kl_bound (z i) (t * h i)).2 (hw i)).trans
    exact le_of_eq (by ring)

theorem penalty_zero (w z h : I → ℝ) (t : ℝ) (hw : ∀ i, 0 ≤ w i) :
    penalty w z h t = 0 ↔ t = 0 ∨ power w h = 0 := by
  constructor
  · intro hz
    by_cases ht : t = 0
    · exact Or.inl ht
    right
    rw [power_zero _ _ hw]
    intro i hi
    rw [penalty, sum_eq_zero_iff_of_nonneg (fun i _ => mul_nonneg (hw i) (kl_bound _ _).1)] at hz
    have he := (mul_eq_zero.mp (hz i (mem_univ _))).resolve_left hi.ne'
    exact (mul_eq_zero.mp ((kl_exact_zero _ _).mp he)).resolve_left ht
  · intro he
    have hb := penalty_bound w z h t hw
    rcases he with ht | hh
    · rw [ht] at hb ⊢
      norm_num at hb
      exact le_antisymm hb.2 hb.1
    · rw [hh, mul_zero, zero_div] at hb
      exact le_antisymm hb.2 hb.1

theorem null_direction (w q z h : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hz : power w h = 0)
    (t : ℝ) : moment w q z h = 0 ∧ saving w q z h t = 0 := by
  have he : moment w q z h = 0 := by
    apply sum_eq_zero
    intro i _
    rcases (hw i).eq_or_lt with hi | hi
    · rw [← hi, zero_mul, zero_mul]
    rw [(power_zero _ _ hw).mp hz i hi, mul_zero]
  rw [exact_saving, he, (penalty_zero _ _ _ _ hw).mpr (Or.inr hz)]
  simp

theorem saving_bounds (w q z h : I → ℝ) (t : ℝ) (hw : ∀ i, 0 ≤ w i) :
    t * moment w q z h - t ^ 2 * power w h / 8 ≤ saving w q z h t ∧
    saving w q z h t ≤ t * moment w q z h := by
  rw [exact_saving]
  obtain ⟨hl, hu⟩ := penalty_bound w z h t hw
  constructor <;> linarith

theorem strict_upper (w q z h : I → ℝ) (t : ℝ) (hw : ∀ i, 0 ≤ w i)
    (hb : 0 < power w h) (ht : t ≠ 0) :
    saving w q z h t < t * moment w q z h := by
  have hp : 0 < penalty w z h t := by
    apply lt_of_le_of_ne (penalty_bound w z h t hw).1
    exact Ne.symm (mt (penalty_zero _ _ _ _ hw).mp (not_or.mpr ⟨ht, hb.ne'⟩))
  rw [exact_saving]
  linarith

theorem wrong_sign (w q z h : I → ℝ) (t : ℝ) (hw : ∀ i, 0 ≤ w i)
    (hb : 0 < power w h) (ht : t ≠ 0) (hs : t * moment w q z h ≤ 0) :
    saving w q z h t < 0 :=
  lt_of_lt_of_le (strict_upper w q z h t hw hb ht) hs

#print axioms saving_zero
#print axioms exact_saving
#print axioms power_nonnegative
#print axioms power_zero
#print axioms penalty_bound
#print axioms penalty_zero
#print axioms null_direction
#print axioms saving_bounds
#print axioms strict_upper
#print axioms wrong_sign

end Gain
