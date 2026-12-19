import Steps

noncomputable section
namespace Gain
open Finset
variable {I : Type} [Fintype I]

def residual (q z : I → ℝ) (i : I) := q i - prob (z i)
def inner (w a b : I → ℝ) := ∑ i, w i * a i * b i

theorem squared_distance (w a b : I → ℝ) (t : ℝ) :
    power w (fun i => a i - t * b i) = power w a - 2 * t * inner w a b + t ^ 2 * power w b := by
  simp only [power, inner, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  ring

theorem residual_fit (w q z h : I → ℝ) (hw : ∀ i, 0 ≤ w i) :
    2 * (power w (residual q z) - power w (fun i => residual q z i - h i)) ≤
      saving w q z h 4 := by
  have hd := squared_distance w (residual q z) h 1
  have hi : inner w (residual q z) h = moment w q z h := rfl
  simp only [one_mul, one_pow, hi] at hd
  linarith [(saving_bounds w q z h 4 hw).1]

/-- The two normal equations needed to compare an arbitrary direction h with its span's fit a. -/
def projected (w q z a h : I → ℝ) : Prop :=
  moment w q z a = power w a ∧ moment w q z h = inner w a h

theorem projection_gain (w q z a : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (ha : moment w q z a = power w a) :
    2 * power w a ≤ saving w q z a 4 := by
  have hb := (saving_bounds w q z a 4 hw).1
  rw [ha] at hb
  linarith

theorem projection_gap (w q z a h : I → ℝ) (hp : projected w q z a h)
    (t : ℝ) :
    2 * power w a - lower (moment w q z h) (power w h) t =
      2 * power w (fun i => a i - (t / 4) * h i) := by
  rw [squared_distance, lower, hp.2]
  ring

theorem projection_optimal (w q z a h : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hp : projected w q z a h) (t : ℝ) :
    lower (moment w q z h) (power w h) t ≤ 2 * power w a ∧
    2 * power w a ≤ saving w q z a 4 := by
  refine ⟨?_, projection_gain w q z a hw hp.1⟩
  rw [← sub_nonneg, projection_gap _ _ _ _ _ hp]
  exact mul_nonneg (by norm_num) (power_nonnegative _ _ hw)

theorem projection_equality (w q z a h : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hp : projected w q z a h) (t : ℝ) :
    lower (moment w q z h) (power w h) t = 2 * power w a ↔
      ∀ i, 0 < w i → t * h i = 4 * a i := by
  rw [eq_comm, ← sub_eq_zero, projection_gap _ _ _ _ _ hp, mul_eq_zero,
      or_iff_right (by norm_num : (2 : ℝ) ≠ 0), power_zero _ _ hw]
  apply forall_congr'
  intro i
  apply forall_congr'
  intro _
  constructor <;> intro he <;> linarith

theorem residual_ceiling (w q z h : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hb : 0 < power w h) :
    value (moment w q z h) (power w h) ≤ 2 * power w (residual q z) := by
  have hp : projected w q z (residual q z) h := by
    refine ⟨?_, rfl⟩
    simp only [moment, residual, power, sq, mul_assoc]
  rw [← (lower_equality _ _ _ hb).mpr rfl]
  exact (projection_optimal _ _ _ _ _ hw hp _).1

#print axioms squared_distance
#print axioms residual_fit
#print axioms projection_gain
#print axioms projection_gap
#print axioms projection_optimal
#print axioms projection_equality
#print axioms residual_ceiling

end Gain
