import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/- The index runs over paired training cells. x and y are signed changes
   of the two decoder scores relative to their own unshuffled controls. -/
noncomputable section
namespace ShuffleGeometry
open Finset
variable {I : Type*} [Fintype I]

def avg (f : I → ℝ) := (∑ i, f i) / Fintype.card I
def ms (x : I → ℝ) := avg (fun i => x i ^ 2)
def rms (x : I → ℝ) := Real.sqrt (ms x)
def align (x y : I → ℝ) := avg (fun i => x i * y i)
def gap (x y : I → ℝ) (i : I) := x i - y i
def common (x y : I → ℝ) (i : I) := (x i + y i) / 2
def differential (x y : I → ℝ) (i : I) := (x i - y i) / 2
def sensitivity (x y : I → ℝ) := ms (gap x y)
def contrast (x y u v : I → ℝ) := avg fun i => gap x y i ^ 2 - gap u v i ^ 2

variable (x y u v : I → ℝ)

omit [Fintype I] in
theorem change_of_gap (i : I) :
    gap x y i - gap u v i = gap (gap x u) (gap y v) i := by
  unfold gap
  ring

omit [Fintype I] in
theorem reconstruct (i : I) :
    common x y i + differential x y i = x i ∧
    common x y i - differential x y i = y i := by
  unfold common differential
  constructor <;> ring

omit [Fintype I] in
theorem orthogonal (i : I) :
    common x y i * differential x y i +
    common x y i * (-differential x y i) = 0 := by ring

theorem ms_nonneg : 0 ≤ ms x := by
  exact div_nonneg (sum_nonneg fun i _ => sq_nonneg (x i)) (Nat.cast_nonneg _)

theorem rms_sq : rms x ^ 2 = ms x := Real.sq_sqrt (ms_nonneg x)

theorem cancellation :
    sensitivity x y = ms x + ms y - 2 * align x y := by
  have h (i : I) : gap x y i ^ 2 = x i ^ 2 + y i ^ 2 - 2 * (x i * y i) := by
    unfold gap
    ring
  unfold sensitivity ms align avg
  simp only [h, sum_sub_distrib, sum_add_distrib, ← mul_sum]
  ring

theorem energy :
    ms x + ms y = 2 * ms (common x y) + 2 * ms (differential x y) := by
  have h (i : I) : x i ^ 2 + y i ^ 2 =
      2 * common x y i ^ 2 + 2 * differential x y i ^ 2 := by
    unfold common differential
    ring
  have hh := sum_congr (s₁ := univ) rfl (fun i _ => h i)
  simp only [sum_add_distrib, ← mul_sum] at hh
  unfold ms avg
  rw [← add_div, hh]
  ring

theorem differential_energy :
    sensitivity x y = 4 * ms (differential x y) := by
  have h (i : I) : gap x y i ^ 2 = 4 * differential x y i ^ 2 := by
    unfold gap differential
    ring
  unfold sensitivity ms avg
  simp only [h, ← mul_sum]
  ring

theorem common_invariance :
    sensitivity (fun i => x i + u i) (fun i => y i + u i) = sensitivity x y := by
  simp only [sensitivity, ms, avg, gap, add_sub_add_right_eq_sub]

theorem zero_iff [Nonempty I] : sensitivity x y = 0 ↔ x = y := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  unfold sensitivity ms avg gap
  rw [div_eq_zero_iff, or_iff_left hn,
      sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (x i - y i))]
  simp [funext_iff, sub_eq_zero]

theorem max_energy :
    sensitivity x y ≤ 2 * (ms x + ms y) := by
  rw [energy, differential_energy]
  linarith [ms_nonneg (common x y)]

theorem rms_nonneg : 0 ≤ rms x := Real.sqrt_nonneg _

theorem alignment_bound :
    |align x y| ≤ rms x * rms y := by
  have h : align x y ^ 2 ≤ ms x * ms y := by
    unfold align ms avg
    rw [div_pow, div_mul_div_comm, ← sq]
    exact div_le_div_of_nonneg_right (sum_mul_sq_le_sq_mul_sq univ x y) (sq_nonneg _)
  apply (sq_le_sq₀ (abs_nonneg _) (mul_nonneg (rms_nonneg _) (rms_nonneg _))).mp
  rw [sq_abs, mul_pow, rms_sq, rms_sq]
  exact h

theorem rms_bounds :
    |rms x - rms y| ≤ rms (gap x y) ∧ rms (gap x y) ≤ rms x + rms y := by
  obtain ⟨h₁, h₂⟩ := abs_le.mp (alignment_bound x y)
  have h : rms (gap x y) ^ 2 = rms x ^ 2 + rms y ^ 2 - 2 * align x y := by
    rw [rms_sq, rms_sq, rms_sq]
    exact cancellation x y
  constructor
  · apply (sq_le_sq₀ (abs_nonneg _) (rms_nonneg _)).mp
    rw [sq_abs, h]
    nlinarith
  · apply (sq_le_sq₀ (rms_nonneg _) (add_nonneg (rms_nonneg _) (rms_nonneg _))).mp
    rw [h]
    nlinarith

theorem contrast_eq :
    contrast x y u v = sensitivity x y - sensitivity u v := by
  unfold contrast sensitivity ms avg
  rw [sum_sub_distrib, sub_div]

theorem early_iff :
    0 < contrast x y u v ↔
      (ms u - ms x) + (ms v - ms y) < 2 * (align u v - align x y) := by
  rw [contrast_eq, cancellation, cancellation]
  constructor <;> intro h <;> linarith

theorem smaller_but_more_sensitive (hx : ms x < ms u) (hy : ms y < ms v)
    (hs : 0 < contrast x y u v) : align x y < align u v := by
  linarith [(early_iff x y u v).mp hs]

theorem example_reversal [Nonempty I] :
    let a : I → ℝ := fun _ => 1
    let b : I → ℝ := fun _ => -1
    let c : I → ℝ := fun _ => 2
    ms a < ms c ∧ ms b < ms c ∧ 0 < contrast a b c c := by
  have k (z : ℝ) : avg (fun _ : I => z) = z := by
    have hn : (Fintype.card I : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    unfold avg
    rw [sum_const, card_univ, nsmul_eq_mul, mul_div_cancel_left₀ _ hn]
  simp only [ms, contrast, gap, k]
  constructor
  · linarith
  · constructor <;> linarith

theorem mean_gap : avg (gap x y) = avg x - avg y := by
  unfold avg gap
  rw [sum_sub_distrib, sub_div]

theorem bias_and_spread [Nonempty I] :
    sensitivity x y = (avg x - avg y) ^ 2 +
      ms (fun i => gap x y i - (avg x - avg y)) := by
  rw [← mean_gap]
  let d := gap x y
  have hn : (Fintype.card I : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have c : (∑ i, d i) = (Fintype.card I : ℝ) * avg d := by
    unfold avg
    exact (mul_div_cancel₀ _ hn).symm
  have h (i : I) : (d i - avg d) ^ 2 =
      d i ^ 2 - 2 * avg d * d i + (avg d) ^ 2 := by ring
  change ms d = avg d ^ 2 + ms (fun i => d i - avg d)
  unfold ms
  simp only [h]
  have unavg (f : I → ℝ) : avg f = (∑ i, f i) / Fintype.card I := rfl
  rw [unavg (fun i => d i ^ 2), unavg (fun i => d i ^ 2 - 2 * avg d * d i + avg d ^ 2),
      sum_add_distrib, sum_sub_distrib, ← mul_sum, c, sum_const, card_univ, nsmul_eq_mul]
  have eq : (∑ i, d i ^ 2) - 2 * avg d * ((Fintype.card I : ℝ) * avg d) +
      (Fintype.card I : ℝ) * avg d ^ 2 =
      (∑ i, d i ^ 2) - (Fintype.card I : ℝ) * avg d ^ 2 := by ring
  rw [eq, sub_div, mul_div_cancel_left₀ _ hn]
  ring

theorem signed_bound [Nonempty I] :
    |avg x - avg y| ≤ rms (gap x y) := by
  apply (sq_le_sq₀ (abs_nonneg _) (rms_nonneg _)).mp
  rw [sq_abs, rms_sq]
  change (avg x - avg y)^2 ≤ sensitivity x y
  rw [bias_and_spread]
  exact le_add_of_nonneg_right (ms_nonneg _)

#print axioms mean_gap
#print axioms bias_and_spread
#print axioms signed_bound
#print axioms change_of_gap
#print axioms reconstruct
#print axioms orthogonal
#print axioms ms_nonneg
#print axioms rms_sq
#print axioms rms_nonneg
#print axioms cancellation
#print axioms energy
#print axioms differential_energy
#print axioms common_invariance
#print axioms zero_iff
#print axioms max_energy
#print axioms alignment_bound
#print axioms rms_bounds
#print axioms contrast_eq
#print axioms early_iff
#print axioms smaller_but_more_sensitive
#print axioms example_reversal
end ShuffleGeometry
