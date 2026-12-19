import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Vote
open Real Finset
variable {I : Type} [Fintype I]

structure Law (I : Type) [Fintype I] where
  p : I → ℝ
  pos : ∀ i, 0 < p i
  mass : ∑ i, p i = 1

theorem law_ext {P Q : Law I} (h : ∀ i, P.p i = Q.p i) : P = Q := by
  cases P
  cases Q
  simp only [Law.mk.injEq]
  exact funext h

def mean (P : Law I) (v : I → ℝ) := ∑ i, P.p i * v i
def Z (P : Law I) (d : I → ℝ) := ∑ i, P.p i * exp (d i)

variable [Nonempty I]

theorem partition_pos (P : Law I) (d : I → ℝ) : 0 < Z P d :=
  sum_pos (fun i _ => mul_pos (P.pos i) (exp_pos _)) univ_nonempty

def tilt (P : Law I) (d : I → ℝ) : Law I where
  p i := P.p i * exp (d i) / Z P d
  pos i := div_pos (mul_pos (P.pos i) (exp_pos _)) (partition_pos P d)
  mass := by simp only [div_eq_mul_inv, ← sum_mul]; exact mul_inv_cancel₀ (partition_pos P d).ne'

def gain (P : Law I) (d : I → ℝ) (y : I) :=
  log ((tilt P d).p y) - log (P.p y)
def interaction (P Q : Law I) (d : I → ℝ) (y : I) :=
  gain Q d y - gain P d y

theorem gain_formula (P : Law I) (d : I → ℝ) (y : I) :
    gain P d y = d y - log (Z P d) := by
  change log (P.p y * exp (d y) / Z P d) - log (P.p y) = _
  rw [log_div (mul_pos (P.pos y) (exp_pos _)).ne' (partition_pos P d).ne',
    log_mul (P.pos y).ne' (exp_pos _).ne', log_exp]
  ring

theorem cross_difference (P Q : Law I) (d : I → ℝ) (y : I) :
    interaction P Q d y = log (Z P d) - log (Z Q d) := by
  rw [interaction, gain_formula, gain_formula]
  ring

theorem log_ratio (P Q : Law I) (d : I → ℝ) (y : I) :
    interaction P Q d y = log (Z P d / Z Q d) := by
  rw [cross_difference, log_div (partition_pos P d).ne' (partition_pos Q d).ne']

theorem label_independent (P Q : Law I) (d : I → ℝ) (y z : I) :
    interaction P Q d y = interaction P Q d z := by
  rw [cross_difference, cross_difference]

theorem zero_iff (P Q : Law I) (d : I → ℝ) (y : I) :
    interaction P Q d y = 0 ↔ Z P d = Z Q d := by
  rw [cross_difference, sub_eq_zero]
  exact ⟨fun h => log_injOn_pos (partition_pos P d) (partition_pos Q d) h,
    fun h => congrArg log h⟩

theorem positive_iff (P Q : Law I) (d : I → ℝ) (y : I) :
    0 < interaction P Q d y ↔ Z Q d < Z P d := by
  rw [cross_difference, sub_pos, log_lt_log_iff (partition_pos Q d) (partition_pos P d)]

omit [Nonempty I] in
theorem shifted_partition (P : Law I) (d : I → ℝ) (c : ℝ) :
    Z P (fun i => d i + c) = Z P d * exp c := by
  simp only [Z, exp_add, sum_mul, mul_assoc]

theorem shift_invariant (P Q : Law I) (d : I → ℝ) (c : ℝ) (y : I) :
    interaction P Q (fun i => d i + c) y = interaction P Q d y := by
  rw [log_ratio, log_ratio, shifted_partition, shifted_partition,
      mul_div_mul_right _ _ (exp_pos c).ne']

theorem constant_iff (P : Law I) (d : I → ℝ) :
    tilt P d = P ↔ ∃ c, ∀ i, d i = c := by
  constructor
  · intro h
    refine ⟨log (Z P d), ?_⟩
    intro i
    have hz : gain P d i = 0 := by rw [gain, h, sub_self]
    exact sub_eq_zero.mp ((gain_formula P d i).symm.trans hz)
  · rintro ⟨c,h⟩
    apply law_ext
    intro i
    have hz : Z P d = exp c := by simp only [Z, h, ← sum_mul, P.mass, one_mul]
    change P.p i * exp (d i) / Z P d = P.p i
    rw [h i, hz, mul_div_cancel_right₀ _ (exp_pos c).ne']

theorem undo (P : Law I) (d : I → ℝ) :
    tilt (tilt P d) (fun i => -(d i)) = P := by
  have hn : Z (tilt P d) (fun i => -(d i)) = 1 / Z P d := by
    have pair (i : I) : (tilt P d).p i * exp (-d i) = P.p i / Z P d := by
      change P.p i * exp (d i) / Z P d * exp (-d i) = _
      rw [exp_neg]
      have h := (exp_pos (d i)).ne'
      field_simp
    rw [Z]
    simp only [pair, div_eq_mul_inv, ← sum_mul, P.mass]
  apply law_ext
  intro i
  change (P.p i * exp (d i) / Z P d) * exp (-d i) / Z (tilt P d) (fun j => -d j) = _
  rw [hn, exp_neg]
  have hz := (partition_pos P d).ne'
  have hi := (exp_pos (d i)).ne'
  field_simp

#print axioms law_ext
#print axioms partition_pos
#print axioms gain_formula
#print axioms cross_difference
#print axioms log_ratio
#print axioms label_independent
#print axioms zero_iff
#print axioms positive_iff
#print axioms shifted_partition
#print axioms shift_invariant
#print axioms constant_iff
#print axioms undo

end Vote
