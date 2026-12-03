import KeyHull
import ExposureRay

namespace KAM.ExposedKeyWrite

def threeKey (i : Fin 3) : ℝ := if i=0 then -1 else if i=1 then 0 else 1

noncomputable def threeValue (i : Fin 3) : ℝ := if i=1 then 1 else 0

noncomputable def threeKeyWrite (q : ℝ) : ℝ :=
  write (fun (_ : Fin 3) => 1) (fun i => q*threeKey i) threeValue

theorem three_key_write_formula (q : ℝ) :
    threeKeyWrite q = 1/(Real.exp (-q)+1+Real.exp q) := by
  have n21 : (2:Fin 3) ≠ 1 := by decide
  norm_num [threeKeyWrite,write,probability,scoreMass,normalizer,Fin.sum_univ_succ,threeKey,threeValue,smul_eq_mul,n21]
  ring_nf

theorem three_key_sharp_global_write_limit :
    (∀ q : ℝ, threeKeyWrite q ≤ 1/3) ∧ threeKeyWrite 0 = 1/3 := by
  constructor
  · intro q
    rw [three_key_write_formula]
    apply (div_le_div_iff₀ (by positivity) (by norm_num : (0:ℝ)<3)).mpr
    linarith only [Real.add_one_le_exp q,Real.add_one_le_exp (-q)]
  · norm_num [three_key_write_formula,Real.exp_zero]

theorem three_key_positive_row_exceeds_bare_dot :
    ∃ p : Fin 3 → ℝ, (∀ i, 0 < p i) ∧ (∑ i,p i)=1 ∧
      (∑ i,p i*threeValue i)=1/2 ∧ ∀ q, threeKeyWrite q < ∑ i,p i*threeValue i := by
  let p : Fin 3 → ℝ := fun i => if i=1 then 1/2 else 1/4
  have n21 : (2:Fin 3) ≠ 1 := by decide
  have total : ∑ i,p i = 1 := by norm_num [p,Fin.sum_univ_succ,n21]
  have value : ∑ i,p i*threeValue i = 1/2 := by norm_num [p,threeValue,Fin.sum_univ_succ,n21]
  refine ⟨p,?_,total,value,?_⟩
  · intro i
    by_cases middle : i=1 <;> norm_num [p,middle]
  · intro q
    rw [value]
    exact (three_key_sharp_global_write_limit.1 q).trans_lt (by norm_num)

end KAM.ExposedKeyWrite
