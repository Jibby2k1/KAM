import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.FunProp

namespace KAM.AntipodalFit

open scoped BigOperators

@[ext] structure Paired (ι : Type*) where
  plus : ι → ℝ
  minus : ι → ℝ

variable {ι : Type*}

def Positive (p : Paired ι) : Prop := ∀ i, 0 < p.plus i ∧ 0 < p.minus i

noncomputable def mass [Fintype ι] (p : Paired ι) : ℝ := ∑ i, (p.plus i + p.minus i)
noncomputable def signed (p : Paired ι) (i : ι) : ℝ := p.plus i - p.minus i

noncomputable def denominator [Fintype ι] (w : ι → ℝ) : ℝ :=
  ∑ i, (Real.exp (w i) + Real.exp (-w i))

noncomputable def dotRow [Fintype ι] (w : ι → ℝ) : Paired ι :=
  ⟨fun i => Real.exp (w i) / denominator w, fun i => Real.exp (-w i) / denominator w⟩

noncomputable def query (p : Paired ι) (i : ι) : ℝ :=
  (Real.log (p.plus i) - Real.log (p.minus i))/2

def LogDot (p : Paired ι) : Prop :=
  ∃ c : ℝ, ∃ w : ι → ℝ, ∀ i,
    Real.log (p.plus i) = c + w i ∧ Real.log (p.minus i) = c - w i

noncomputable def relativeTerm (p q : ℝ) : ℝ :=
  p*(Real.log p - Real.log q)

noncomputable def forwardKL [Fintype ι] (p q : Paired ι) : ℝ :=
  ∑ i, (relativeTerm (p.plus i) (q.plus i) + relativeTerm (p.minus i) (q.minus i))

theorem dot_denominator_pos [Fintype ι] [Nonempty ι] (w : ι → ℝ) :
    0 < denominator w := by
  unfold denominator
  exact Finset.sum_pos (fun i _ => add_pos (Real.exp_pos _) (Real.exp_pos _)) Finset.univ_nonempty

theorem dot_row_positive_normalized [Fintype ι] [Nonempty ι] (w : ι → ℝ) :
    Positive (dotRow w) ∧ mass (dotRow w) = 1 := by
  have hd := dot_denominator_pos w
  refine ⟨fun i => ⟨div_pos (Real.exp_pos _) hd, div_pos (Real.exp_pos _) hd⟩,?_⟩
  unfold mass dotRow
  simp_rw [div_eq_mul_inv, ←add_mul]
  rw [←Finset.sum_mul]
  exact mul_inv_cancel₀ hd.ne'

theorem dot_row_logit [Fintype ι] [Nonempty ι] (w : ι → ℝ) (i : ι) :
    Real.log ((dotRow w).plus i) = -Real.log (denominator w)+w i ∧
    Real.log ((dotRow w).minus i) = -Real.log (denominator w)-w i := by
  have h := (dot_denominator_pos w).ne'
  simp only [dotRow, Real.log_div (Real.exp_ne_zero _) h,Real.log_exp]
  constructor <;> ring

theorem dot_row_query_unique [Fintype ι] [Nonempty ι] (w : ι → ℝ) : query (dotRow w) = w := by
  funext i
  rw [query,(dot_row_logit w i).1,(dot_row_logit w i).2]
  ring

theorem product_log_dot (p : Paired ι) (hp : Positive p) (c : ℝ)
    (hc : ∀ i, p.plus i * p.minus i = c) :
    ∀ i, Real.log (p.plus i) = Real.log c/2 + query p i ∧
         Real.log (p.minus i) = Real.log c/2 - query p i := by
  intro i
  have h := Real.log_mul (hp i).1.ne' (hp i).2.ne'
  rw [hc i] at h
  unfold query
  constructor <;> linarith

theorem dot_log_affine_characterization [Fintype ι] [Nonempty ι] {p : Paired ι}
    (hp : Positive p) (hm : mass p = 1) :
    LogDot p ↔ ∃ w : ι → ℝ, p = dotRow w := by
  constructor
  · rintro ⟨c,w,logs⟩
    have plus (i : ι) : p.plus i = Real.exp c * Real.exp (w i) := by
      rw [←Real.exp_add,←(logs i).1,Real.exp_log (hp i).1]
    have minus (i : ι) : p.minus i = Real.exp c * Real.exp (-w i) := by
      rw [←Real.exp_add,←sub_eq_add_neg,←(logs i).2,Real.exp_log (hp i).2]
    have norm : Real.exp c * denominator w = 1 := by
      rw [← hm]
      unfold mass denominator
      simp only [Finset.mul_sum,mul_add,←plus,←minus]
    refine ⟨w,?_⟩
    apply Paired.ext
    · funext i
      change p.plus i = Real.exp (w i)/denominator w
      apply (eq_div_iff (dot_denominator_pos w).ne').2
      rw [plus i, mul_comm (Real.exp c) (Real.exp (w i)),mul_assoc,norm,mul_one]
    · funext i
      change p.minus i = Real.exp (-w i)/denominator w
      apply (eq_div_iff (dot_denominator_pos w).ne').2
      rw [minus i, mul_comm (Real.exp c) (Real.exp (-w i)),mul_assoc,norm,mul_one]
  · rintro ⟨w,rfl⟩
    exact ⟨-Real.log (denominator w),w,dot_row_logit w⟩

theorem product_realizes_exact_dot [Fintype ι] [Nonempty ι] (p : Paired ι) (hp : Positive p)
    (hm : mass p = 1) (c : ℝ) (hc : ∀ i, p.plus i * p.minus i = c) :
    p = dotRow (query p) := by
  obtain ⟨w,hw⟩ := (dot_log_affine_characterization hp hm).mp
    ⟨Real.log c/2,query p,product_log_dot p hp c hc⟩
  conv_rhs => rw [hw,dot_row_query_unique]
  exact hw

theorem dot_equal_pair_products [Fintype ι] [Nonempty ι] (w : ι → ℝ) (i : ι) :
    ((dotRow w).plus i) * ((dotRow w).minus i) = (denominator w)⁻¹^2 := by
  change Real.exp (w i)/denominator w * (Real.exp (-w i)/denominator w) = _
  rw [div_mul_div_comm,←Real.exp_add,add_neg_cancel,Real.exp_zero,←pow_two,one_div,inv_pow]

theorem positive_dot_pair_product_iff [Fintype ι] [Nonempty ι] (p : Paired ι)
    (hp : Positive p) (hm : mass p = 1) :
    (∃ w : ι → ℝ, p = dotRow w) ↔ (∃ c > 0, ∀ i, p.plus i*p.minus i = c) := by
  constructor
  · rintro ⟨w,rfl⟩
    have hz := dot_denominator_pos w
    exact ⟨(denominator w)⁻¹^2, pow_pos (inv_pos.mpr hz) _, dot_equal_pair_products w⟩
  · rintro ⟨c,_,hprod⟩
    exact ⟨query p, product_realizes_exact_dot p hp hm c hprod⟩

theorem relative_term_bound {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    p-q ≤ relativeTerm p q := by
  have h := Real.log_le_sub_one_of_pos (div_pos hq hp)
  rw [Real.log_div hq.ne' hp.ne'] at h
  have hm := mul_le_mul_of_nonneg_left h hp.le
  have hq' : p*(q/p-1) = q-p := by field_simp [hp.ne']
  rw [hq'] at hm
  unfold relativeTerm
  linarith

theorem relative_term_strict {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (hne : p ≠ q) :
    p-q < relativeTerm p q := by
  have hd : q/p ≠ 1 := fun z => hne (by simpa using ((div_eq_iff hp.ne').mp z).symm)
  have h := Real.log_lt_sub_one_of_pos (div_pos hq hp) hd
  rw [Real.log_div hq.ne' hp.ne'] at h
  have hm := mul_lt_mul_of_pos_left h hp
  have hq' : p*(q/p-1) = q-p := by field_simp [hp.ne']
  rw [hq'] at hm
  unfold relativeTerm
  linarith

private theorem sum_gibbs_residual [Fintype ι] (p q : Paired ι) :
    (∑ i, ((relativeTerm (p.plus i) (q.plus i) - (p.plus i-q.plus i)) +
           (relativeTerm (p.minus i) (q.minus i) - (p.minus i-q.minus i)))) =
      forwardKL p q - (mass p-mass q) := by
  unfold forwardKL mass
  rw [←Finset.sum_sub_distrib,←Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intros
  ring

theorem forward_KL_nonneg_and_eq_iff [Fintype ι] {p q : Paired ι}
    (hp : Positive p) (hq : Positive q) (hm : mass p = mass q) :
    0 ≤ forwardKL p q ∧ (forwardKL p q = 0 ↔ p = q) := by
  let A (i : ι) := relativeTerm (p.plus i) (q.plus i) - (p.plus i-q.plus i)
  let B (i : ι) := relativeTerm (p.minus i) (q.minus i) - (p.minus i-q.minus i)
  have ha i : 0 ≤ A i := sub_nonneg.mpr (relative_term_bound (hp i).1 (hq i).1)
  have hb i : 0 ≤ B i := sub_nonneg.mpr (relative_term_bound (hp i).2 (hq i).2)
  have nn : ∀ i ∈ (Finset.univ : Finset ι), 0 ≤ A i + B i := fun i _ => add_nonneg (ha i) (hb i)
  have he : (∑ i, (A i+B i)) = forwardKL p q := by rw [sum_gibbs_residual,hm,sub_self,sub_zero]
  constructor
  · rw [←he]
    exact Finset.sum_nonneg nn
  · constructor
    · intro eq
      have per := (Finset.sum_eq_zero_iff_of_nonneg nn).mp (he.trans eq)
      apply Paired.ext
      · funext i
        by_contra hne
        have ha0 : 0 < A i := sub_pos.mpr (relative_term_strict (hp i).1 (hq i).1 hne)
        linarith only [ha0,hb i,per i (Finset.mem_univ _)]
      · funext i
        by_contra hne
        have hb0 : 0 < B i := sub_pos.mpr (relative_term_strict (hp i).2 (hq i).2 hne)
        linarith only [hb0,ha i,per i (Finset.mem_univ _)]
    · rintro rfl
      simp [forwardKL,relativeTerm]

theorem forward_KL_pythagorean [Fintype ι] {p q r : Paired ι}
    (weight : mass p = mass q) (moment : ∀ i, signed p i = signed q i)
    (lq : LogDot q) (lr : LogDot r) :
    forwardKL p r = forwardKL p q + forwardKL q r := by
  obtain ⟨cq,w,qlog⟩ := lq
  obtain ⟨cr,v,rlog⟩ := lr
  have h : forwardKL p r - forwardKL p q - forwardKL q r = 0 := by
    unfold forwardKL
    rw [←Finset.sum_sub_distrib,←Finset.sum_sub_distrib]
    have hz : (∑ i, ((p.plus i+p.minus i)-(q.plus i+q.minus i))*(cq-cr)) = 0 := by
      rw [←Finset.sum_mul,Finset.sum_sub_distrib,←mass,←mass,weight,sub_self,zero_mul]
    rw [←hz]
    apply Finset.sum_congr rfl
    intro i _
    unfold relativeTerm
    rw [(qlog i).1,(qlog i).2,(rlog i).1,(rlog i).2]
    have he := moment i
    unfold signed at he
    linear_combination (w i-v i)*he
  linarith

theorem paired_product_unique_forward_KL [Fintype ι] [Nonempty ι]
    (p q : Paired ι) (hq : Positive q) (hpMass : mass p = 1) (hqMass : mass q = 1)
    (moment_match : ∀ i, signed p i = signed q i) (c : ℝ) (prod : ∀ i, q.plus i*q.minus i = c) :
    q = dotRow (query q) ∧
    ∀ w, forwardKL p q ≤ forwardKL p (dotRow w) ∧
         (forwardKL p q = forwardKL p (dotRow w) ↔ w = query q) := by
  have realize := product_realizes_exact_dot q hq hqMass c prod
  refine ⟨realize,fun w => ?_⟩
  have ⟨hr,hrMass⟩ := dot_row_positive_normalized w
  have lq : LogDot q := ⟨Real.log c/2,query q,product_log_dot q hq c prod⟩
  have lr : LogDot (dotRow w) := ⟨-Real.log (denominator w),w,dot_row_logit w⟩
  have py := forward_KL_pythagorean (hpMass.trans hqMass.symm) moment_match lq lr
  have ⟨nn,eq⟩ := forward_KL_nonneg_and_eq_iff hq hr (hqMass.trans hrMass.symm)
  refine ⟨by linarith,?_⟩
  constructor
  · intro h
    have he := eq.mp (by linarith)
    rw [he,dot_row_query_unique]
  · rintro rfl
    rw [←realize]

noncomputable def blockX (a b : ℝ) : ℝ := (1+a^2-b^2)/2

noncomputable def fitTwo (a b : ℝ) : Paired (Fin 2) :=
  ⟨fun i => if i=0 then (blockX a b+a)/2 else (1-blockX a b+b)/2,
   fun i => if i=0 then (blockX a b-a)/2 else (1-blockX a b-b)/2⟩

theorem normalized_target_feasible_two (p : Paired (Fin 2)) (hp : Positive p) (hm : mass p = 1) :
    |signed p 0| + |signed p 1| < 1 := by
  have hab (i : Fin 2) : |signed p i| < p.plus i + p.minus i := by
    unfold signed
    exact abs_lt.mpr ⟨by linarith [(hp i).1],by linarith [(hp i).2]⟩
  rw [mass,Fin.sum_univ_two] at hm
  linarith only [hab 0,hab 1,hm]

theorem positive_chord_blocks (a b : ℝ) (feasible : |a|+|b| < 1) :
    |a| < blockX a b ∧ |b| < 1-blockX a b := by
  have aa := abs_nonneg a
  have bb := abs_nonneg b
  have h₁ := mul_pos (show 0 < 1-|a|-|b| by linarith) (show 0 < 1-|a|+|b| by linarith)
  have h₂ := mul_pos (show 0 < 1-|b|-|a| by linarith) (show 0 < 1-|b|+|a| by linarith)
  have qa := sq_abs a
  have qb := sq_abs b
  unfold blockX
  constructor <;> nlinarith only [h₁,h₂,qa,qb]

theorem fit_two_positive (a b : ℝ) (feasible : |a|+|b| < 1) : Positive (fitTwo a b) := by
  have h := positive_chord_blocks a b feasible
  intro i
  fin_cases i
  · simp [fitTwo]
    exact ⟨by linarith only [h.1, (show -|a| ≤ a by linarith [show (-a) ≤ |a| by simpa using le_abs_self (-a)])],by linarith only [h.1,le_abs_self a]⟩
  · simp [fitTwo]
    exact ⟨by linarith only [h.2, (show -|b| ≤ b by linarith [show (-b) ≤ |b| by simpa using le_abs_self (-b)])],by linarith only [h.2,le_abs_self b]⟩

theorem fit_two_mass (a b : ℝ) : mass (fitTwo a b) = 1 := by
  rw [mass,Fin.sum_univ_two]
  simp [fitTwo,blockX]
  ring

theorem fit_two_moments (a b : ℝ) :
    signed (fitTwo a b) 0 = a ∧ signed (fitTwo a b) 1 = b := by
  constructor <;> simp [fitTwo,signed] <;> ring

theorem fit_two_pair_product (a b : ℝ) :
    ∀ i : Fin 2, (fitTwo a b).plus i * (fitTwo a b).minus i =
      (fitTwo a b).plus 0 * (fitTwo a b).minus 0 := by
  intro i
  fin_cases i
  · rfl
  · simp [fitTwo,blockX]
    ring

theorem fit_two_x_block (a b : ℝ) : (fitTwo a b).plus 0 + (fitTwo a b).minus 0 = blockX a b := by
  simp [fitTwo]
  ring

theorem fit_two_optimum (p : Paired (Fin 2)) (hp : Positive p) (hm : mass p = 1) :
    let q := fitTwo (signed p 0) (signed p 1)
    Positive q ∧ mass q = 1 ∧ q = dotRow (query q) ∧
      ∀ w, forwardKL p q ≤ forwardKL p (dotRow w) ∧
           (forwardKL p q = forwardKL p (dotRow w) ↔ w = query q) := by
  dsimp only
  let a := signed p 0
  let b := signed p 1
  let q := fitTwo a b
  have hq := fit_two_positive a b (normalized_target_feasible_two p hp hm)
  have hmass := fit_two_mass a b
  have matching (i : Fin 2) : signed p i = signed q i := by
    fin_cases i
    · exact (fit_two_moments a b).1.symm
    · exact (fit_two_moments a b).2.symm
  exact ⟨hq,hmass,paired_product_unique_forward_KL p q hq hm hmass matching
    (q.plus 0*q.minus 0) (fit_two_pair_product a b)⟩

theorem fit_two_zero_deficit_iff (p : Paired (Fin 2)) (hp : Positive p) (hm : mass p = 1) :
    let q := fitTwo (signed p 0) (signed p 1)
    forwardKL p q = 0 ↔ p.plus 0*p.minus 0 = p.plus 1*p.minus 1 := by
  let q := fitTwo (signed p 0) (signed p 1)
  change forwardKL p q = 0 ↔ _
  obtain ⟨hq,hqMass,_,opt⟩ := fit_two_optimum p hp hm
  have hkl := forward_KL_nonneg_and_eq_iff hp hq (hm.trans hqMass.symm)
  constructor
  · intro eq
    have hh := hkl.2.mp eq
    rw [hh]
    exact (fit_two_pair_product (signed p 0) (signed p 1) 1).symm
  · intro h
    have hp_prod (i : Fin 2) : p.plus i*p.minus i = p.plus 0*p.minus 0 := by
      fin_cases i
      · rfl
      · exact h.symm
    have hrow := product_realizes_exact_dot p hp hm _ hp_prod
    have hle := (opt (query p)).1
    rw [←hrow] at hle
    have hzero := (forward_KL_nonneg_and_eq_iff hp hp rfl).2.mpr rfl
    linarith only [hkl.1, hle, hzero]

theorem fit_two_positive_x_order (a : ℝ) (ha : 0 < a) (ha1 : a < 1) :
    let q := fitTwo a 0
    q.minus 0 < q.minus 1 ∧ q.minus 1 = q.plus 1 ∧ q.plus 1 < q.plus 0 := by
  have p := mul_pos ha (sub_pos.mpr ha1)
  have q := mul_pos ha (show 0 < a+1 by linarith)
  simp only [fitTwo, blockX]
  norm_num
  constructor
  · nlinarith only [p]
  · nlinarith only [q]

theorem fit_two_positive_y_order (b : ℝ) (hb : 0 < b) (hb1 : b < 1) :
    let q := fitTwo 0 b
    q.minus 1 < q.minus 0 ∧ q.minus 0 = q.plus 0 ∧ q.plus 0 < q.plus 1 := by
  have p := mul_pos hb (sub_pos.mpr hb1)
  have q := mul_pos hb (show 0 < b+1 by linarith)
  simp only [fitTwo, blockX]
  norm_num
  constructor
  · nlinarith only [p]
  · nlinarith only [q]

end KAM.AntipodalFit
