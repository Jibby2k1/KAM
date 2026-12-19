import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

open Finset
noncomputable section
namespace ResidualNull
variable {I J D : Type*} [Fintype I] [Fintype J] [Fintype D]

def avg (f : I → ℝ) := (∑ i, f i) / (Fintype.card I : ℝ)
def dot (x y : D → ℝ) := ∑ d, x d * y d
def gram (x : I → D → ℝ) (i j : I) := dot (x i) (x j)
def energy (x : I → D → ℝ) := avg (fun i => gram x i i)
def centered (x : I → D → ℝ) := ∀ d, ∑ i, x i d = 0
def off (f : I → I → ℝ) := (∑ i, ∑ j, f i j) - ∑ i, f i i
def pairMean (f : I → I → ℝ) :=
  off f / ((Fintype.card I : ℝ) * ((Fintype.card I : ℝ) - 1))
def score (w f : I → I → ℝ) := off (fun i j => w i j * f i j)

theorem avg_sum (f : I → J → ℝ) :
    avg (fun i => ∑ j, f i j) = ∑ j, avg (fun i => f i j) := by
  unfold avg
  rw [sum_comm]
  simp only [div_eq_mul_inv, sum_mul]

theorem avg_const [Nonempty I] (c : ℝ) : avg (fun _ : I => c) = c := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := (Nat.cast_pos.mpr Fintype.card_pos).ne'
  simp only [avg, sum_const, card_univ, nsmul_eq_mul]
  field_simp

theorem avg_sub (f g : I → ℝ) : avg (fun i => f i - g i) = avg f - avg g := by
  simp only [avg, sum_sub_distrib, sub_div]

theorem avg_add (f g : I → ℝ) : avg (fun i => f i + g i) = avg f + avg g := by
  simp only [avg, sum_add_distrib, add_div]

theorem avg_mul (f : I → ℝ) (c : ℝ) : avg (fun i => c * f i) = c * avg f := by
  rw [avg, avg, ← mul_sum]
  ring

theorem avg_off (f : I → J → J → ℝ) :
    avg (fun i => off (f i)) = off (fun a b => avg (fun i => f i a b)) := by
  simp only [off, avg_sub, avg_sum]

theorem off_constant (c : ℝ) :
    off (fun _ _ : I => c) =
      (Fintype.card I : ℝ) * ((Fintype.card I : ℝ) - 1) * c := by
  simp only [off, sum_const, card_univ, nsmul_eq_mul]
  ring

theorem off_only [DecidableEq I] (f : I → I → ℝ) :
    off f = ∑ i, ∑ j, if i = j then 0 else f i j := by
  have h (i j : I) : (if i = j then 0 else f i j) =
      f i j - (if i = j then f i j else 0) := by
    split <;> simp
  simp only [h, sum_sub_distrib, sum_ite_eq, mem_univ, if_true, off]

theorem off_congr {f g : I → I → ℝ} (h : ∀ i j, i ≠ j → f i j = g i j) :
    off f = off g := by
  classical
  rw [off_only, off_only]
  refine sum_congr rfl (fun i _ => sum_congr rfl (fun j _ => ?_))
  by_cases hij : i = j
  · simp [hij]
  · rw [if_neg hij, if_neg hij, h i j hij]

theorem independent (x : I → D → ℝ) (y : J → D → ℝ) :
    avg (fun i => avg (fun j => dot (x i) (y j))) =
      dot (fun d => avg (fun i => x i d)) (fun d => avg (fun j => y j d)) := by
  simp only [dot, avg_sum, avg_mul]
  apply sum_congr rfl
  intro d _
  simp only [avg, ← Finset.sum_mul]
  ring

theorem full_total (x : I → D → ℝ) :
    (∑ i, ∑ j, gram x i j) = ∑ d, (∑ i, x i d)^2 := by
  unfold gram dot
  simp_rw [sum_comm (s := (univ : Finset I)) (t := (univ : Finset D))]
  simp only [← mul_sum, ← sum_mul, sq]

theorem distinct_centered {x : I → D → ℝ} (hx : centered x) :
    pairMean (gram x) = -(energy x) / ((Fintype.card I : ℝ) - 1) := by
  rw [pairMean, off, full_total]
  unfold centered at hx
  simp only [hx, zero_pow (by decide : 2 ≠ 0), sum_const_zero, zero_sub, energy, avg]
  simp only [div_eq_mul_inv, mul_inv_rev]
  ring

def meanVec (x : I → D → ℝ) (d : D) := avg (fun i => x i d)
def demean (x : I → D → ℝ) (i : I) (d : D) := x i d - meanVec x d

omit [Fintype D] in
theorem empirical_center [Nonempty I] (x : I → D → ℝ) : centered (demean x) := by
  intro d
  have hn : (Fintype.card I : ℝ) ≠ 0 := (Nat.cast_pos.mpr Fintype.card_pos).ne'
  simp only [demean, meanVec, avg, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
  field_simp
  ring

end ResidualNull
#print axioms ResidualNull.avg_sum
#print axioms ResidualNull.avg_const
#print axioms ResidualNull.avg_sub
#print axioms ResidualNull.avg_add
#print axioms ResidualNull.avg_mul
#print axioms ResidualNull.avg_off
#print axioms ResidualNull.off_constant
#print axioms ResidualNull.off_only
#print axioms ResidualNull.off_congr
#print axioms ResidualNull.independent
#print axioms ResidualNull.full_total
#print axioms ResidualNull.distinct_centered
#print axioms ResidualNull.empirical_center
