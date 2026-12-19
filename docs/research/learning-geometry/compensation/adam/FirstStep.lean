import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Data.Fintype.BigOperators

noncomputable section
namespace FirstStep
open Finset

def rescale (e g : ℝ) : ℝ := g / (|g| + e)

def move (e η w g : ℝ) : ℝ := -η * (rescale e g + w)

theorem rescale_strict {e : ℝ} (he : 0 < e) : StrictMono (rescale e) := by
  intro x y h
  unfold rescale
  rw [div_lt_div_iff₀ (add_pos_of_nonneg_of_pos (abs_nonneg x) he)
    (add_pos_of_nonneg_of_pos (abs_nonneg y) he)]
  have lt := mul_lt_mul_of_pos_right h he
  rcases le_total 0 x with hx|hx
  · rw [abs_of_nonneg hx, abs_of_nonneg (hx.trans h.le)]
    linarith
  rcases le_total y 0 with hy|hy
  · rw [abs_of_nonpos hx, abs_of_nonpos hy]
    linarith
  rw [abs_of_nonpos hx, abs_of_nonneg hy]
  nlinarith [mul_nonpos_of_nonpos_of_nonneg hx hy]

theorem moves_reverse {e η : ℝ} (he : 0 < e) (hr : 0 < η) (w : ℝ) :
    StrictAnti (move e η w) := by
  intro x y h
  have l := add_lt_add_left (rescale_strict he h) w
  unfold move
  exact mul_lt_mul_of_neg_left (by linarith) (neg_lt_zero.mpr hr)

theorem half_gap {a b u : ℝ} (h : (u-a)*(u-b) < 0) :
    (u - (a+b)/2)^2 < ((a-b)/2)^2 := by
  nlinarith

theorem strict_bound {e η : ℝ} (he : 0 < e) (hr : 0 < η) (w x y : ℝ) (hne : x ≠ y) :
    (move e η w ((x+y)/2) - (move e η w x + move e η w y)/2)^2 <
    ((move e η w x - move e η w y)/2)^2 := by
  have rev := moves_reverse he hr w
  apply half_gap
  rcases lt_or_gt_of_ne hne with h|h
  · exact mul_neg_of_neg_of_pos
      (sub_neg.mpr (rev (by linarith))) (sub_pos.mpr (rev (by linarith)))
  · exact mul_neg_of_pos_of_neg
      (sub_pos.mpr (rev (by linarith))) (sub_neg.mpr (rev (by linarith)))

theorem weak_bound {e η : ℝ} (he : 0 < e) (hr : 0 < η) (w x y : ℝ) :
    (move e η w ((x+y)/2) - (move e η w x + move e η w y)/2)^2 ≤
    ((move e η w x - move e η w y)/2)^2 := by
  by_cases h : x = y
  · rw [h, show (y+y)/2=y by ring]
    apply le_of_eq
    ring
  exact (strict_bound he hr w x y h).le

theorem vector_bound {I : Type} [Fintype I] {e η : ℝ} (he : 0 < e) (hr : 0 < η)
    (w x y : I → ℝ) (hne : x ≠ y) :
    ∑ i, (move e η (w i) ((x i + y i)/2) - (move e η (w i) (x i) + move e η (w i) (y i))/2)^2 <
    ∑ i, ((move e η (w i) (x i) - move e η (w i) (y i))/2)^2 := by
  obtain ⟨i,hi⟩ := Function.ne_iff.mp hne
  exact sum_lt_sum (fun j _ => weak_bound he hr (w j) (x j) (y j))
    ⟨i, mem_univ i, strict_bound he hr (w i) (x i) (y i) hi⟩

theorem extremal {e η t : ℝ} (he : 0 < e) (hr : 0 < η) (ht : 0 < t) (w : ℝ) :
    (move e η w ((-t+3*t)/2) - (move e η w (-t) + move e η w (3*t))/2) /
      ((move e η w (3*t) - move e η w (-t))/2) = 3*t / (3*t + 2*e) := by
  have s := moves_reverse he hr w (show -t < 3*t by linarith)
  rw [show (-t+3*t)/2 = t by ring,
    div_eq_iff (ne_of_lt (div_neg_of_neg_of_pos (sub_neg.mpr s) (by norm_num)))]
  unfold move rescale
  have ht3 : 0 < 3*t := by positivity
  rw [abs_neg, abs_of_pos ht, abs_of_pos ht3]
  have h1 := add_pos ht he
  have h2 := add_pos ht3 he
  have h3 : 0 < 3*t+2*e := by positivity
  field_simp
  ring

theorem sharp {e η : ℝ} (he : 0 < e) (hr : 0 < η) (w : ℝ) {c : ℝ} (hc : c < 1) :
    ∃ t : ℝ, 0 < t ∧ c <
    (move e η w ((-t+3*t)/2) - (move e η w (-t) + move e η w (3*t))/2) /
      ((move e η w (3*t) - move e η w (-t))/2) := by
  let t := e / (1 - c)
  have ht : 0 < t := div_pos he (sub_pos.mpr hc)
  refine ⟨t, ht, ?_⟩
  rw [extremal he hr ht w, lt_div_iff₀ (show 0 < 3*t+2*e by positivity)]
  have et : t*(1-c) = e := div_mul_cancel₀ e (sub_pos.mpr hc).ne'
  nlinarith [mul_lt_mul_of_pos_right hc he]

#print axioms rescale_strict
#print axioms moves_reverse
#print axioms half_gap
#print axioms strict_bound
#print axioms weak_bound
#print axioms vector_bound
#print axioms extremal
#print axioms sharp
end FirstStep
