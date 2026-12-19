import Balance
noncomputable section
namespace Paired
open Finset Real

def sign (x : ℝ) := x = 1 ∨ x = -1

theorem xor_margin {a b : ℝ} (ha : sign a) (hb : sign b) :
    (|a+b| - |a-b|)/2 = a*b := by
  rcases ha with rfl|rfl <;> rcases hb with rfl|rfl <;> norm_num

theorem tanh_one_positive : 0 < tanh 1 := by
  have hp := exp_pos 1
  have hn := exp_pos (-1)
  have hlt : exp (-1) < exp 1 := exp_lt_exp.mpr (by norm_num)
  rw [tanh_eq_sinh_div_cosh, sinh_eq, cosh_eq]
  exact div_pos (by linarith) (by linarith)

def factor := sqrt 8 / (2*tanh 1)

theorem factor_pos : 0 < factor :=
  div_pos (sqrt_pos.mpr (by norm_num)) (mul_pos (by norm_num) tanh_one_positive)

variable {V : Type} [AddCommGroup V] [Module ℝ V]

/-- Two active units. The remaining six receive the zero form. -/
def witness (A B : V →ₗ[ℝ] ℝ) : Reader V (Fin 8) where
  W i := if i = 0 then factor • (A+B) else if i = 1 then factor • (A-B) else 0
  a _ := 0
  b i := if i = 0 then 1 else -1

theorem witness_term (A B : V →ₗ[ℝ] ℝ) (x : V) (i : Fin 8) :
    unit abs ((witness A B).a i) ((witness A B).b i) ((witness A B).W i x) =
    (if i = 0 then tanh 1 * factor * |A x + B x| else 0) +
    (if i = 1 then -(tanh 1 * factor * |A x - B x|) else 0) := by
  by_cases h : i = 0
  · subst i
    simp +decide [unit, witness, mul_assoc]
    left
    rw [← mul_add, abs_mul, abs_of_pos factor_pos]
  · by_cases k : i = 1
    · subst i
      simp +decide [unit, witness, abs_mul, abs_of_pos factor_pos, mul_assoc, tanh_neg]
    · simp [unit, witness, h, k]

theorem realized (A B : V →ₗ[ℝ] ℝ) (x : V) :
    score abs (witness A B) x = (|A x + B x| - |A x - B x|)/2 := by
  simp only [score, witness_term, sum_add_distrib, Fintype.card_fin]
  simp only [sum_ite_eq', mem_univ, if_true]
  norm_num
  unfold factor
  have hc := tanh_one_positive.ne'
  have hn : sqrt 8 ≠ 0 := (sqrt_pos.mpr (by norm_num)).ne'
  field_simp
  ring

theorem realized_sign (A B : V →ₗ[ℝ] ℝ) (x : V) (ha : sign (A x)) (hb : sign (B x)) :
    score abs (witness A B) x = A x * B x := by
  rw [realized, xor_margin ha hb]

theorem pair_margin (A B : V →ₗ[ℝ] ℝ) (x y : V) (ha : sign (A x)) (hb : sign (B x))
    (hA : A y = A x) (hB : B y = -(B x)) :
    score abs (witness A B) x - score abs (witness A B) y = 2 * (A x * B x) := by
  have hby : sign (B y) := by
    rw [hB]
    rcases hb with hb|hb <;> simp [sign, hb]
  rw [realized_sign A B x ha hb, realized_sign A B y (hA.symm ▸ ha) hby, hA, hB]
  ring

theorem correct_key (A B : V →ₗ[ℝ] ℝ) (x y : V) (ha : sign (A x)) (hb : sign (B x))
    (hA : A y = A x) (hB : B y = -(B x)) :
    credit (A x * B x) (score abs (witness A B) x - score abs (witness A B) y) = 1 := by
  rw [pair_margin A B x y ha hb hA hB]
  rcases ha with h|h <;> rcases hb with k|k <;> norm_num [credit,h,k]

#print axioms xor_margin
#print axioms tanh_one_positive
#print axioms factor_pos
#print axioms witness_term
#print axioms realized
#print axioms realized_sign
#print axioms pair_margin
#print axioms correct_key

end Paired
