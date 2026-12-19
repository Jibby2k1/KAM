import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Hinge
open Finset Real
variable {I : Type} [Fintype I]

def partition (z : I → ℝ) := ∑ i, exp (z i)
def weight (z : I → ℝ) (i : I) := exp (z i) / partition z
def avg (z : I → ℝ) (f : ℝ → ℝ) := ∑ i, weight z i * f (z i)
def center (z : I → ℝ) := avg z id
def pos (x : ℝ) := max x 0
def variance (z : I → ℝ) := avg z (fun x => (x - center z)^2)
def energy (z : I → ℝ) := avg z (fun x => (pos (x - center z))^2)
def slope (τ : ℝ) (z : I → ℝ) := if τ < variance z then energy z / variance z else 0
def residual (μ b x : ℝ) := pos (x - μ) - b * (x - μ)
def output (μ b a x : ℝ) := x + a * residual μ b x
def edit (τ a : ℝ) (z : I → ℝ) (i : I) := output (center z) (slope τ z) a (z i)
def cutoff : ℝ := 1 / 10^20

theorem constant_shift (z : I → ℝ) (c : ℝ) :
    weight (fun i => z i + c) = weight z := by
  funext i
  simp only [weight, partition, exp_add, ← sum_mul, mul_div_mul_right _ _ (exp_pos _).ne']

variable [Nonempty I]

theorem partition_pos (z : I → ℝ) : 0 < partition z :=
  sum_pos (fun _ _ => exp_pos _) univ_nonempty

theorem positive (z : I → ℝ) (i : I) : 0 < weight z i :=
  div_pos (exp_pos _) (partition_pos z)

theorem mass (z : I → ℝ) : ∑ i, weight z i = 1 := by
  simp only [weight, div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ (partition_pos z).ne'

theorem equal_iff (z t : I → ℝ) :
    weight t = weight z ↔ ∃ c : ℝ, ∀ i, t i = z i + c := by
  constructor
  · intro h
    refine ⟨log (partition t) - log (partition z), ?_⟩
    intro i
    have hl := congrArg log (congrFun h i)
    simp only [weight, log_div (exp_pos _).ne' (partition_pos _).ne', log_exp] at hl
    linarith
  · rintro ⟨c,h⟩
    rw [show t = fun i => z i + c from funext h, constant_shift]

theorem variance_zero (z : I → ℝ) :
    variance z = 0 ↔ ∀ i, z i = center z := by
  unfold variance avg
  rw [sum_eq_zero_iff_of_nonneg (fun i _ => mul_nonneg (positive z i).le (sq_nonneg _))]
  simp [mul_eq_zero, (positive z _).ne', sub_eq_zero]

theorem variance_zero_unchanged (z : I → ℝ) (hv : variance z = 0) (τ a : ℝ) :
    edit τ a z = z := by
  funext i
  have hi := (variance_zero z).mp hv i
  simp [edit, output, residual, hi, pos]

theorem constant_variance (z : I → ℝ) (c : ℝ) (h : ∀ i, z i = c) :
    variance z = 0 := by
  have hm : center z = c := by simp only [center, avg, id, h, ← sum_mul, mass, one_mul]
  rw [variance_zero, hm]
  exact h

theorem energy_range (z : I → ℝ) :
    0 ≤ energy z ∧ energy z ≤ variance z := by
  refine ⟨sum_nonneg fun i _ => mul_nonneg (positive z i).le (sq_nonneg _), ?_⟩
  apply sum_le_sum
  intro i _
  apply mul_le_mul_of_nonneg_left _ (positive z i).le
  rcases le_total (z i - center z) 0 with h|h
  · simp only [pos, max_eq_right h, zero_pow (by decide : 2 ≠ 0)]
    exact sq_nonneg _
  · simp only [pos, max_eq_left h, le_refl]

theorem slope_range (τ : ℝ) (z : I → ℝ) : 0 ≤ slope τ z ∧ slope τ z ≤ 1 := by
  obtain ⟨hn,hl⟩ := energy_range z
  have hv := hn.trans hl
  unfold slope
  split
  · refine ⟨div_nonneg hn hv, ?_⟩
    rcases hv.eq_or_lt with h|h
    · simp [← h]
    · exact (div_le_one h).mpr hl
  · exact ⟨le_rfl,zero_le_one⟩

#print axioms constant_shift
#print axioms partition_pos
#print axioms positive
#print axioms mass
#print axioms equal_iff
#print axioms variance_zero
#print axioms variance_zero_unchanged
#print axioms constant_variance
#print axioms energy_range
#print axioms slope_range

end Hinge
