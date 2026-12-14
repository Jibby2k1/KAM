import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases

namespace Teacher
open Real Finset
noncomputable section
variable {ι : Type*} [Fintype ι]

def law (p : ι → ℝ) := (∀ i, 0 < p i) ∧ ∑ i, p i = 1
def kl (t p : ι → ℝ) := ∑ i, t i * log (t i / p i)
def gain (p q : ι → ℝ) (i : ι) := log (q i) - log (p i)

theorem saving (t : ι → ℝ) {p q : ι → ℝ}
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) :
    kl t p - kl t q = ∑ i, t i * gain p q i := by
  rw [kl, kl, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  by_cases h : t i = 0
  · simp [h]
  rw [gain, log_div h (hp i).ne', log_div h (hq i).ne']
  ring

theorem observedGap (t : ι → ℝ) {p q : ι → ℝ}
    (ht : ∑ i, t i = 1) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (y : ι) :
    kl t p - kl t q - gain p q y = ∑ i, t i * (gain p q i - gain p q y) := by
  simp_rw [saving t hp hq, mul_sub, sum_sub_distrib, ← sum_mul, ht, one_mul]

theorem lawGap (t d : ι → ℝ) {p q : ι → ℝ}
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) :
    kl t p - kl t q - ∑ i, d i * gain p q i = ∑ i, (t i - d i) * gain p q i := by
  rw [saving t hp hq, ← sum_sub_distrib]
  exact sum_congr rfl (fun i _ => (sub_mul _ _ _).symm)

omit [Fintype ι] in
theorem scoreOrder {p q : ι → ℝ} (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (y : ι) :
    gain p q y < 0 ↔ q y < p y := by
  rw [gain, sub_neg, log_lt_log_iff (hq y) (hp y)]

def t2 : Fin 2 → ℝ := ![1/2,1/2]
def p2 : Fin 2 → ℝ := ![3/4,1/4]
def q2 : Fin 2 → ℝ := ![1/2,1/2]

theorem lawsTwo : law t2 ∧ law p2 ∧ law q2 := by
  unfold law
  refine ⟨⟨?_,?_⟩,⟨?_,?_⟩,⟨?_,?_⟩⟩
  all_goals try intro i; fin_cases i
  all_goals norm_num [t2,p2,q2,Fin.sum_univ_two]

theorem two : kl t2 q2 < kl t2 p2 ∧ gain p2 q2 0 < 0 := by
  obtain ⟨_,hp,hq⟩ := lawsTwo
  constructor
  · rw [← sub_pos, saving t2 hp.1 hq.1, Fin.sum_univ_two]
    have h := log_lt_log (by norm_num : 0 < (3/4:ℝ) * (1/4))
      (by norm_num : (3/4:ℝ) * (1/4) < (1/2)*(1/2))
    rw [log_mul (by norm_num) (by norm_num), log_mul (by norm_num) (by norm_num)] at h
    norm_num [gain,t2,p2,q2] at h ⊢
    linarith
  · rw [scoreOrder hp.1 hq.1]
    norm_num [p2,q2]

def t3 : Fin 3 → ℝ := fun i => if i = 0 then 1/2 else 1/4
def p3 : Fin 3 → ℝ := fun i => if i = 0 then 2/5 else if i = 1 then 1/20 else 11/20
def q3 : Fin 3 → ℝ := fun i => if i = 0 then 3/10 else 7/20

theorem lawsThree : law t3 ∧ law p3 ∧ law q3 := by
  unfold law
  refine ⟨⟨?_,?_⟩,⟨?_,?_⟩,⟨?_,?_⟩⟩
  all_goals try intro i; fin_cases i
  all_goals norm_num [t3,p3,q3,show (2:Fin 3) ≠ 0 by decide,show (2:Fin 3) ≠ 1 by decide,Fin.sum_univ_three]

theorem three : kl t3 q3 < kl t3 p3 ∧ gain p3 q3 0 < 0 ∧
    gain t3 p3 0 < 0 ∧ gain t3 q3 0 < 0 := by
  obtain ⟨ht,hp,hq⟩ := lawsThree
  rw [← sub_pos, saving t3 hp.1 hq.1, Fin.sum_univ_three, scoreOrder hp.1 hq.1,
    scoreOrder ht.1 hp.1, scoreOrder ht.1 hq.1]
  have h := log_lt_log (by norm_num : 0 < (2/5:ℝ)*(2/5)*(1/20)*(11/20))
    (by norm_num : (2/5:ℝ)*(2/5)*(1/20)*(11/20) < (3/10)*(3/10)*(7/20)*(7/20))
  repeat rw [log_mul (by norm_num) (by norm_num)] at h
  norm_num [gain,t3,p3,q3,show (2:Fin 3) ≠ 0 by decide,show (2:Fin 3) ≠ 1 by decide] at h ⊢
  linarith

end
end Teacher
#print axioms Teacher.saving
#print axioms Teacher.observedGap
#print axioms Teacher.lawGap
#print axioms Teacher.scoreOrder
#print axioms Teacher.lawsTwo
#print axioms Teacher.two
#print axioms Teacher.lawsThree
#print axioms Teacher.three
