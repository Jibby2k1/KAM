import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
A single query and head. L and O are the mean unshifted exponentiated scores.
V and U are one value coordinate averaged within each group by unshifted attention.
-/
namespace AccessBank
noncomputable section
open Finset
def gate (L O : ℝ) := O / (15 * L + O)
def readout (a V U : ℝ) := (1 - a) * V + a * U

theorem range {L O : ℝ} (hl : 0 < L) (ho : 0 < O) :
    0 < gate L O ∧ gate L O < 1 := by
  have hd : 0 < 15 * L + O := by linarith
  exact ⟨div_pos ho hd, (div_lt_one hd).mpr (by linarith)⟩

theorem equal_prior {L : ℝ} (hl : 0 < L) : gate L L = 1/16 := by
  unfold gate
  have hd : 15*L+L ≠ 0 := by linarith
  field_simp
  ring

theorem prior_threshold {L O : ℝ} (hl : 0 < L) (ho : 0 < O) :
    1/16 < gate L O ↔ L < O := by
  rw [gate,lt_div_iff₀ (show 0 < 15 * L + O by linarith)]
  constructor <;> intro h <;> linarith

theorem bias_log {n : ℝ} (hn : 0 < n) (t : ℝ) :
    Real.exp (t + Real.log (97/(15*n))) = Real.exp t * (97/(15*n)) := by
  rw [Real.exp_add,Real.exp_log (div_pos (by norm_num) (mul_pos (by norm_num) hn))]

theorem key_count_cancel {L O n : ℝ} (hl : 0 < L) (ho : 0 < O) (hn : 0 < n) :
    ((97/(15*n)) * (n*O)) / (97*L + (97/(15*n)) * (n*O)) = gate L O := by
  have h : 97/(15*n) * (n*O) = 97*O/15 := by
    field_simp
  rw [h,gate]
  have h1 : 97*L+97*O/15 ≠ 0 := by linarith
  have h2 : 15*L+O ≠ 0 := by linarith
  field_simp

theorem mixture {L O : ℝ} (hl : 0 < L) (ho : 0 < O) (V U : ℝ) :
    (15 * L * V + O * U)/(15 * L + O) = readout (gate L O) V U := by
  have h : 15*L+O ≠ 0 := by linarith
  unfold readout gate
  field_simp
  ring

theorem removal (a V U : ℝ) :
    readout a V U - V = a * (U-V) := by
  unfold readout
  ring

theorem unchanged_iff {a : ℝ} (ha : 0 < a) (V U : ℝ) :
    readout a V U = V ↔ U = V := by
  rw [← sub_eq_zero, removal, mul_eq_zero, or_iff_right ha.ne', sub_eq_zero]

theorem order_split (a b V U W : ℝ) :
    readout a V U - readout b V W =
    (a-b)*((U+W)/2 - V) + ((a+b)/2)*(U-W) := by
  unfold readout
  ring

theorem equal_mass {a : ℝ} (ha : 0 < a) (V U W : ℝ) :
    readout a V U = readout a V W ↔ U = W := by
  unfold readout
  exact (add_right_inj _).trans (mul_right_inj' ha.ne')

variable {I : Type*} [Fintype I]
def raw (s v : I → ℝ) := ∑ i, Real.exp (s i) * v i
def den (s : I → ℝ) := ∑ i, Real.exp (s i)
def bank (L V : ℝ) (s v : I → ℝ) :=
  readout (gate L (den s / Fintype.card I)) V (raw s v / den s)

theorem matched_pair_permutation (L V : ℝ) (s v : I → ℝ) (π : Equiv.Perm I) :
    bank L V (s ∘ π) (v ∘ π) = bank L V s v := by
  have hs : den (s ∘ π) = den s := Equiv.sum_comp π (fun i => Real.exp (s i))
  have hv : raw (s ∘ π) (v ∘ π) = raw s v := Equiv.sum_comp π (fun i => Real.exp (s i)*v i)
  unfold bank
  rw [hs,hv]
end
end AccessBank
#print axioms AccessBank.range
#print axioms AccessBank.equal_prior
#print axioms AccessBank.prior_threshold
#print axioms AccessBank.bias_log
#print axioms AccessBank.key_count_cancel
#print axioms AccessBank.mixture
#print axioms AccessBank.removal
#print axioms AccessBank.unchanged_iff
#print axioms AccessBank.order_split
#print axioms AccessBank.equal_mass
#print axioms AccessBank.matched_pair_permutation
