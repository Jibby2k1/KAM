import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Aggregated savings X and Y are measured in bits on native and normalized
renderings. N and M count scored bytes, after excluding the first token.
The same algebra applies to any paired resample with positive byte totals.
-/
noncomputable section
namespace PairedFormat
open Real Finset

def bpb (loss bytes : ℝ) := loss / (log 2 * bytes)
def saving (base adjusted : ℝ) := (base - adjusted) / log 2
def paired (X Y N : ℝ) := (X-Y) / N
def separate (X Y N M : ℝ) := X/N - Y/M

theorem savings_bpb (base adjusted N : ℝ) :
    bpb base N - bpb adjusted N = saving base adjusted / N := by
  unfold bpb saving
  rw [← sub_div, div_eq_mul_inv, mul_inv, div_eq_mul_inv, div_eq_mul_inv, mul_assoc]

theorem saving_pos {base adjusted : ℝ} :
    0 < saving base adjusted ↔ adjusted < base := by
  have h : 0 < log 2 := log_pos (by norm_num)
  rw [saving, lt_div_iff₀ h, zero_mul, sub_pos]

theorem paired_pos {X Y N : ℝ} (hN : 0 < N) :
    0 < paired X Y N ↔ Y < X := by
  rw [paired, lt_div_iff₀ hN, zero_mul, sub_pos]

theorem replace_denominator (X Y : ℝ) {N M : ℝ} (hN : 0 < N) (hM : 0 < M) :
    paired X Y M = N/M * paired X Y N := by
  unfold paired
  field_simp

theorem paired_same_sign (X Y : ℝ) {N M : ℝ} (hN : 0 < N) (hM : 0 < M) :
    0 < paired X Y N ↔ 0 < paired X Y M := by
  rw [paired_pos hN, paired_pos hM]

theorem identity_control (X N : ℝ) : paired X X N = 0 := by
  simp [paired]

theorem equal_bytes (X Y N : ℝ) : separate X Y N N = paired X Y N := by
  rw [separate, paired, sub_div]

theorem denominator_term (X Y : ℝ) {N M : ℝ} (hN : 0 < N) (hM : 0 < M) :
    separate X Y N M = paired X Y N - Y * (N-M) / (N*M) := by
  unfold separate paired
  field_simp
  ring

theorem compression_bound {Y N M : ℝ} (X : ℝ) (hY : 0 ≤ Y) (hM : 0 < M) (h : M ≤ N) :
    separate X Y N M ≤ paired X Y N := by
  have hN := lt_of_lt_of_le hM h
  rw [denominator_term X Y hN hM]
  exact sub_le_self _ (div_nonneg (mul_nonneg hY (sub_nonneg.mpr h)) (mul_pos hN hM).le)

theorem reversal {X Y N M : ℝ} (hN : 0 < N) (hM : 0 < M) :
    (0 < paired X Y N ∧ separate X Y N M < 0) ↔ (Y < X ∧ X*M < Y*N) := by
  rw [paired_pos hN, separate, sub_neg, div_lt_div_iff₀ hN hM]

theorem example_reversal :
    paired 12 10 120 = 1/60 ∧ paired 12 10 80 = 1/40 ∧ separate 12 10 120 80 = -1/40 := by
  norm_num [paired, separate]

theorem ratio_of_sums {ι : Type} (s : Finset ι) (X Y N w : ι → ℝ)
    (h : ∀ i ∈ s, 0 < N i) :
    paired (∑ i ∈ s, w i * X i) (∑ i ∈ s, w i * Y i) (∑ i ∈ s, w i * N i) =
    (∑ i ∈ s, w i * N i * paired (X i) (Y i) (N i)) / (∑ i ∈ s, w i * N i) := by
  unfold paired
  rw [← sum_sub_distrib]
  congr 1
  apply sum_congr rfl
  intro i hi
  have hn := (h i hi).ne'
  field_simp
end PairedFormat
end
#print axioms PairedFormat.savings_bpb
#print axioms PairedFormat.saving_pos
#print axioms PairedFormat.paired_pos
#print axioms PairedFormat.replace_denominator
#print axioms PairedFormat.paired_same_sign
#print axioms PairedFormat.identity_control
#print axioms PairedFormat.equal_bytes
#print axioms PairedFormat.denominator_term
#print axioms PairedFormat.compression_bound
#print axioms PairedFormat.reversal
#print axioms PairedFormat.example_reversal
#print axioms PairedFormat.ratio_of_sums
