import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace AbsentTangent
noncomputable section
open Real
variable {ι : Type} [Fintype ι]
def dot (p d : ι → ℝ) := ∑ i, p i * d i
def z (p d : ι → ℝ) (t : ℝ) := ∑ i, p i * exp (t*d i)
def mass (m : ℝ) (p d : ι → ℝ) (t : ℝ) :=
  m*z p d t / (1-m + m*z p d t)
variable {p d : ι → ℝ} {m : ℝ}

theorem zZero (hp : ∑ i, p i = 1) : z p d 0 = 1 := by simp [z,hp]

theorem zDeriv (p d : ι → ℝ) : HasDerivAt (z p d) (dot p d) 0 := by
  apply HasDerivAt.fun_sum (A := fun i t => p i * exp (t * d i))
  intro i _
  simpa [Function.comp_def] using (((hasDerivAt_exp _).comp (0:ℝ)
    ((hasDerivAt_id' (0:ℝ)).mul_const (d i))).const_mul (p i))

theorem massDeriv (hp : ∑ i, p i = 1) (m : ℝ) (d : ι → ℝ) :
    HasDerivAt (mass m p d) (m*(1-m)*dot p d) 0 := by
  have h := (zDeriv p d).const_mul m
  have k := h.const_add (1-m)
  have a : 1 - m + m * z p d 0 = 1 := by rw [zZero hp]; ring
  have e := h.div k (by change 1 - m + m * z p d 0 ≠ 0; rw [a]; norm_num)
  convert e using 1
  simp only [zZero hp]
  field_simp
  ring

theorem tangent (hp : ∑ i, p i = 1) (hm : 0 < m) (hl : m < 1) :
    deriv (mass m p d) 0 = 0 ↔ dot p d = 0 := by
  rw [(massDeriv hp m d).deriv, mul_eq_zero]
  simp [(mul_pos hm (sub_pos.mpr hl)).ne']

section
variable [DecidableEq ι]
def update (p : ι → ℝ) (y : ι) (i : ι) := (if i = y then 1 else 0) - p i

theorem updateSum (hp : ∑ i, p i = 1) (y : ι) :
    ∑ i, update p y i = 0 := by simp [update,Finset.sum_sub_distrib,hp]

theorem updateSlope (p : ι → ℝ) (y : ι) :
    dot p (update p y) = p y - dot p p := by
  simp [dot,update,mul_sub,Finset.sum_sub_distrib]

theorem exampleUp :
    let a : Bool → ℝ := fun i => if i then 3/4 else 1/4
    ∑ i, update a true i = 0 ∧ deriv (mass (1/2) a (update a true)) 0 = 1/32 := by
  intro a
  have h : ∑ i, a i = 1 := by norm_num [a,Fintype.sum_bool]
  refine ⟨updateSum h _, ?_⟩
  rw [(massDeriv h _ _).deriv,updateSlope]
  norm_num [a,dot,Fintype.sum_bool]

end
def project (p d : ι → ℝ) (i : ι) := d i - dot p d / dot p p * p i
def energy (v w : ι → ℝ) := ∑ i, (v i - w i)^2

theorem posNorm (hp : ∑ i, p i = 1) : 0 < dot p p := by
  have hn : ∃ i, p i ≠ 0 := by
    by_contra! h
    simp [h] at hp
  obtain ⟨j,hj⟩ := hn
  exact Finset.sum_pos' (fun i _ => mul_self_nonneg (p i))
    ⟨j,Finset.mem_univ _,mul_self_pos.mpr hj⟩

theorem projectTangent (hp : ∑ i, p i = 1) (d : ι → ℝ) : dot p (project p d) = 0 := by
  have h : dot p (project p d) = dot p d - (dot p d / dot p p) * dot p p := by
    unfold project dot
    rw [Finset.mul_sum,← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [h,div_mul_cancel₀ _ (posNorm hp).ne',sub_self]

theorem pythagoras (hp : ∑ i, p i = 1) {w : ι → ℝ} (hw : dot p w = 0) (d : ι → ℝ) :
    energy d w = energy d (project p d) + energy (project p d) w := by
  have h : energy d w = energy d (project p d) + energy (project p d) w +
      2*(dot p d / dot p p)*(dot p (project p d) - dot p w) := by
    unfold energy dot
    rw [← Finset.sum_sub_distrib, Finset.mul_sum,← Finset.sum_add_distrib,
        ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    unfold project dot
    ring
  rw [h,projectTangent hp,hw]
  ring

theorem unique (hp : ∑ i, p i = 1) {w : ι → ℝ} (hw : dot p w = 0)
    (hne : project p d ≠ w) : energy d (project p d) < energy d w := by
  obtain ⟨j,hj⟩ := Function.ne_iff.mp hne
  have h : 0 < energy (project p d) w := Finset.sum_pos' (fun i _ => sq_nonneg _)
    ⟨j, Finset.mem_univ _, sq_pos_of_ne_zero (sub_ne_zero.mpr hj)⟩
  rw [pythagoras hp hw]
  exact lt_add_of_pos_right _ h

theorem tangentLeak (hp : ∑ i, p i = 1) (hpos : ∀ i, 0 < p i)
    (hd : dot p d = 0) (hne : ∃ j, d j ≠ 0) (hm : 0 < m) (hl : m < 1)
    {t : ℝ} (ht : t ≠ 0) : m < mass m p d t := by
  obtain ⟨j,hj⟩ := hne
  have zgt : 1 < z p d t := by
    have eq : (∑ i, p i * (t*d i + 1)) = t * dot p d + ∑ i, p i := by
      unfold dot
      rw [Finset.mul_sum,← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hd,hp,mul_zero,zero_add] at eq
    rw [← eq]
    exact Finset.sum_lt_sum (fun i _ =>
       mul_le_mul_of_nonneg_left (add_one_le_exp _) (hpos i).le)
       ⟨j,Finset.mem_univ _,mul_lt_mul_of_pos_left
          (add_one_lt_exp (mul_ne_zero ht hj)) (hpos j)⟩
  rw [mass,lt_div_iff₀ (add_pos (sub_pos.mpr hl) (mul_pos hm (lt_trans zero_lt_one zgt)))]
  nlinarith [mul_pos (mul_pos hm (sub_pos.mpr hl)) (sub_pos.mpr zgt)]

def repair (p d : ι → ℝ) (i : ι) := d i - log (z p d 1)

theorem zRepair (hz : 0 < z p d 1) : z p (repair p d) 1 = 1 := by
  have h : z p (repair p d) 1 = z p d 1 / z p d 1 := by
    unfold z
    rw [div_eq_mul_inv,Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    rw [repair,one_mul,exp_sub,exp_log hz,one_mul,div_eq_mul_inv,← mul_assoc]
    rfl
  rw [h,div_self hz.ne']

theorem exactMass (hz : 0 < z p d 1) (m : ℝ) : mass m p (repair p d) 1 = m := by
  rw [mass,zRepair hz]
  ring_nf

theorem exactGap (p d : ι → ℝ) (i j : ι) :
    repair p d i - repair p d j = d i - d j := by
  unfold repair
  ring
end

noncomputable section
open Real
variable {ι : Type} [Fintype ι]
def total (x : ι → ℝ) := ∑ i, exp (x i)
def patched (x d : ι → ℝ) (i : ι) :=
  x i + d i - (log (total (x+d)) - log (total x))

theorem totalPos [Nonempty ι] (x : ι → ℝ) : 0 < total x := by
  exact Finset.sum_pos (fun i _ => exp_pos _) Finset.univ_nonempty

theorem patchedTotal [Nonempty ι] (x d : ι → ℝ) :
    total (patched x d) = total x := by
  have h : total (patched x d) = total (x+d) * (total (x+d) / total x)⁻¹ := by
    unfold total
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    rw [patched,exp_sub,exp_sub,exp_log (totalPos _),exp_log (totalPos _),div_eq_mul_inv]
    rfl
  rw [h]
  have hx := (totalPos x).ne'
  have hy := (totalPos (x+d)).ne'
  field_simp

theorem seenProbability [Nonempty ι] (x d : ι → ℝ) (seenWeight seenTotal : ℝ) :
    seenWeight / (seenTotal + total (patched x d)) =
    seenWeight / (seenTotal + total x) := by rw [patchedTotal]

theorem conditional [Nonempty ι] (x d : ι → ℝ) (i : ι) :
    exp (patched x d i) / total (patched x d) =
    exp (x i + d i) / total (x+d) := by
  rw [patchedTotal,patched,exp_sub,exp_sub,exp_log (totalPos _),exp_log (totalPos _)]
  have hx := (totalPos x).ne'
  have hy := (totalPos (x+d)).ne'
  field_simp

theorem equivalence [Nonempty ι] (x d : ι → ℝ) :
    log (z (fun i => exp (x i) / total x) d 1) =
    log (total (x+d)) - log (total x) := by
  have h : z (fun i => exp (x i) / total x) d 1 = total (x+d) / total x := by
    unfold z total
    rw [div_eq_mul_inv,Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    simp only [one_mul, Pi.add_apply,exp_add,div_eq_mul_inv]
    ring
  rw [h,log_div (totalPos _).ne' (totalPos _).ne']
end
end AbsentTangent
#print axioms AbsentTangent.zZero
#print axioms AbsentTangent.zDeriv
#print axioms AbsentTangent.massDeriv
#print axioms AbsentTangent.tangent
#print axioms AbsentTangent.updateSum
#print axioms AbsentTangent.updateSlope
#print axioms AbsentTangent.exampleUp
#print axioms AbsentTangent.posNorm
#print axioms AbsentTangent.projectTangent
#print axioms AbsentTangent.pythagoras
#print axioms AbsentTangent.unique
#print axioms AbsentTangent.tangentLeak
#print axioms AbsentTangent.zRepair
#print axioms AbsentTangent.exactMass
#print axioms AbsentTangent.exactGap
#print axioms AbsentTangent.totalPos
#print axioms AbsentTangent.patchedTotal
#print axioms AbsentTangent.seenProbability
#print axioms AbsentTangent.conditional
#print axioms AbsentTangent.equivalence
