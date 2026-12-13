import Mathlib.Tactic.Linarith
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
A scalar bias applied to an entire vocabulary group at fixed logits.
A and B are the sums of unnormalized weights for rare and common tokens.
Use d = 1 for a rare observation and d = 0 for a common observation.
-/
noncomputable section
namespace GroupBias
open Real Finset

variable {J : Type} [Fintype J]

theorem shifted_sum (z : J → ℝ) (b : ℝ) :
    ∑ j, exp (z j + b) = exp b * ∑ j, exp (z j) := by
  rw [mul_sum]
  exact sum_congr rfl fun j _ => by rw [exp_add,mul_comm]

theorem rank (x y b : ℝ) : x + b ≤ y + b ↔ x ≤ y :=
  add_le_add_iff_right b

theorem conditional (z : J → ℝ) (j : J) (b : ℝ) :
    exp (z j + b) / (∑ k, exp (z k + b)) = exp (z j) / (∑ k, exp (z k)) := by
  rw [shifted_sum,exp_add,mul_comm (exp (z j)),mul_div_mul_left _ _ (exp_pos b).ne']

theorem split (W G Z : ℝ) (hW : 0 < W) (hG : 0 < G) (hZ : 0 < Z) :
    -log (W/Z) = -log (G/Z) + -log (W/G) := by
  rw [log_div hW.ne' hZ.ne',log_div hG.ne' hZ.ne',log_div hW.ne' hG.ne']
  ring

def total (A B b : ℝ) := exp b * A + B
def mass (A B b : ℝ) := exp b * A / total A B b
def loss (A B z d b : ℝ) := -log (exp (z + d*b) / total A B b)
variable {A B : ℝ} (hA : 0 < A) (hB : 0 < B)
include hA hB

theorem positive (b : ℝ) : 0 < total A B b :=
  add_pos (mul_pos (exp_pos b) hA) hB

theorem bounds (b : ℝ) : 0 < mass A B b ∧ mass A B b < 1 := by
  exact ⟨div_pos (mul_pos (exp_pos b) hA) (positive hA hB b),
    (div_lt_one (positive hA hB b)).mpr (lt_add_of_pos_right _ hB)⟩

theorem odds (b : ℝ) : mass A B b / (1 - mass A B b) = exp b * A / B := by
  have hz := (positive hA hB b).ne'
  have hm := (sub_pos.mpr (bounds hA hB b).2).ne'
  rw [div_eq_iff hm]
  unfold mass
  have hb := hB.ne'
  field_simp
  unfold total
  ring

theorem expression (z d b : ℝ) : loss A B z d b = log (total A B b) - (z + d*b) := by
  rw [loss,log_div (exp_pos _).ne' (positive hA hB b).ne',log_exp,neg_sub]

theorem increment (z d b : ℝ) :
    loss A B z d b - loss A B z d 0 =
      log (1 + (exp b - 1) * mass A B 0) - d*b := by
  have hz := (positive hA hB 0).ne'
  have h : 1 + (exp b - 1) * mass A B 0 = total A B b / total A B 0 := by
    unfold mass
    field_simp
    simp only [total,exp_zero]
    ring
  rw [h,log_div (positive hA hB b).ne' hz,expression hA hB,expression hA hB]
  ring

theorem monotone_mass : StrictMono (mass A B) := by
  intro b c h
  have hh := mul_lt_mul_of_pos_right (mul_lt_mul_of_pos_right (exp_lt_exp.mpr h) hA) hB
  rw [mass,mass,div_lt_div_iff₀ (positive hA hB b) (positive hA hB c)]
  unfold total
  linarith only [hh]

theorem tangent (z d b c : ℝ) :
    (mass A B b - d)*(c-b) ≤ loss A B z d c - loss A B z d b := by
  let r := log (total A B c / total A B b)
  have hb := positive hA hB b
  have hc := positive hA hB c
  have hm := bounds hA hB b
  have h₁ := mul_le_mul_of_nonneg_left (add_one_le_exp (c-b-r)) hm.1.le
  have h₂ := mul_le_mul_of_nonneg_left (add_one_le_exp (-r)) (sub_nonneg.mpr hm.2.le)
  have he : exp r = total A B c / total A B b := exp_log (div_pos hc hb)
  have ht : mass A B b * exp (c-b-r) + (1-mass A B b) * exp (-r) = 1 := by
    rw [exp_sub,exp_sub,exp_neg,he]
    have hn := hb.ne'
    have hk := hc.ne'
    have hx := (exp_pos b).ne'
    unfold mass
    field_simp
    unfold total
    ring
  have hr : r = log (total A B c) - log (total A B b) := log_div hc.ne' hb.ne'
  rw [expression hA hB,expression hA hB]
  linarith only [h₁,h₂,ht,hr]

omit hA hB in
theorem dev_bound {I : Type} [Fintype I] (u v z d : I → ℝ)
    (hu : ∀ i, 0 < u i) (hv : ∀ i, 0 < v i)
    (b c : ℝ) :
    ((∑ i, mass (u i) (v i) b) - ∑ i, d i) * (c-b) ≤
      (∑ i, loss (u i) (v i) (z i) (d i) c) - ∑ i, loss (u i) (v i) (z i) (d i) b := by
  have hs := sum_le_sum (s := univ) (fun i _ => tangent (hu i) (hv i) (z i) (d i) b c)
  rw [← sum_mul,sum_sub_distrib,sum_sub_distrib] at hs
  exact hs

omit hA hB in
theorem dev_optimal {I : Type} [Fintype I] (u v z d : I → ℝ)
    (hu : ∀ i, 0 < u i) (hv : ∀ i, 0 < v i)
    (b c : ℝ) (h : ∑ i, mass (u i) (v i) b = ∑ i, d i) :
    ∑ i, loss (u i) (v i) (z i) (d i) b ≤ ∑ i, loss (u i) (v i) (z i) (d i) c := by
  have hs := dev_bound u v z d hu hv b c
  rw [h,sub_self,zero_mul] at hs
  exact sub_nonneg.mp hs

omit hA hB in
theorem boundary_optimal {I : Type} [Fintype I] (u v z d : I → ℝ)
    (hu : ∀ i, 0 < u i) (hv : ∀ i, 0 < v i)
    (b c : ℝ) (h : (b ≤ c ∧ ∑ i, d i ≤ ∑ i, mass (u i) (v i) b) ∨
      (c ≤ b ∧ ∑ i, mass (u i) (v i) b ≤ ∑ i, d i)) :
    ∑ i, loss (u i) (v i) (z i) (d i) b ≤ ∑ i, loss (u i) (v i) (z i) (d i) c := by
  apply sub_nonneg.mp
  apply le_trans _ (dev_bound u v z d hu hv b c)
  rcases h with h|h
  · exact mul_nonneg (sub_nonneg.mpr h.2) (sub_nonneg.mpr h.1)
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h.2) (sub_nonpos.mpr h.1)

end GroupBias
end
#print axioms GroupBias.shifted_sum
#print axioms GroupBias.rank
#print axioms GroupBias.conditional
#print axioms GroupBias.split
#print axioms GroupBias.positive
#print axioms GroupBias.bounds
#print axioms GroupBias.odds
#print axioms GroupBias.expression
#print axioms GroupBias.increment
#print axioms GroupBias.monotone_mass
#print axioms GroupBias.tangent
#print axioms GroupBias.dev_optimal
#print axioms GroupBias.dev_bound
#print axioms GroupBias.boundary_optimal
