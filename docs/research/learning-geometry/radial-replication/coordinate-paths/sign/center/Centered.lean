import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
open Finset Real
namespace Centered
noncomputable section
variable {ι : Type}
structure Law (S : Finset ι) where
  mass : ι → ℝ
  positive : ∀ i ∈ S, 0 < mass i
  unit : ∑ i ∈ S, mass i = 1

variable {S : Finset ι} (p e r s : Law S)
def loss (q : Law S) (i : ι) := -log (q.mass i)
def actual (i : ι) := loss e i - (loss r i + loss s i)/2
def kl (m : Law S) := ∑ i ∈ S, p.mass i * log (p.mass i / m.mass i)
def expected := kl p e - (kl p r + kl p s)/2
def residual (i : ι) := actual e r s i - expected p e r s
def variance := ∑ i ∈ S, p.mass i * residual p e r s i ^ 2

theorem model_mean : (∑ i ∈ S, p.mass i * actual e r s i) = expected p e r s := by
  unfold expected
  rw [div_eq_mul_inv]
  unfold kl
  rw [← sum_add_distrib,sum_mul,← sum_sub_distrib]
  refine sum_congr rfl fun i hi => ?_
  have hp := (p.positive i hi).ne'
  rw [Real.log_div hp (e.positive i hi).ne',Real.log_div hp (r.positive i hi).ne',
    Real.log_div hp (s.positive i hi).ne']
  unfold actual loss
  ring

theorem zero_mean : ∑ i ∈ S, p.mass i * residual p e r s i = 0 := by
  unfold residual
  simp only [mul_sub,sum_sub_distrib,← sum_mul,model_mean,p.unit]
  ring

theorem two_laws (q : ι → ℝ) (hu : ∑ i ∈ S, q i = 1) :
    ∑ i ∈ S, q i * residual p e r s i =
      ∑ i ∈ S, (q i - p.mass i) * actual e r s i := by
  unfold residual
  simp only [mul_sub,sub_mul,sum_sub_distrib,← sum_mul,model_mean,hu]
  ring

theorem gap (q : Law S) :
    ∑ i ∈ S, q.mass i * residual p e r s i = expected q e r s - expected p e r s := by
  rw [two_laws p e r s q.mass q.unit]
  simp only [sub_mul,sum_sub_distrib,model_mean]

theorem second_moment :
    variance p e r s = (∑ i ∈ S, p.mass i * (actual e r s i)^2) -
      (expected p e r s)^2 := by
  calc
    _ = ∑ i ∈ S, (p.mass i * (actual e r s i)^2 -
        2*expected p e r s*(p.mass i * actual e r s i) +
        (expected p e r s)^2 * p.mass i) := by
      unfold variance residual
      exact sum_congr rfl fun _ _ => by ring
    _ = _ := by
      rw [sum_add_distrib,sum_sub_distrib,← mul_sum,← mul_sum,model_mean,p.unit]
      ring

def chi (q : ι → ℝ) := ∑ i ∈ S, (q i-p.mass i)^2 / p.mass i

theorem bound (q : ι → ℝ) :
    (∑ i ∈ S, q i * residual p e r s i)^2 ≤ chi p q * variance p e r s := by
  let u := fun i => (q i - p.mass i) / Real.sqrt (p.mass i)
  let v := fun i => Real.sqrt (p.mass i) * residual p e r s i
  have uv : ∑ i ∈ S, u i * v i = ∑ i ∈ S, q i * residual p e r s i := by
    calc
      _ = ∑ i ∈ S, (q i - p.mass i) * residual p e r s i := by
        refine sum_congr rfl fun i hi => ?_
        have pos := Real.sqrt_pos_of_pos (p.positive i hi)
        unfold u v
        field_simp
      _ = _ := by simp only [sub_mul,sum_sub_distrib,zero_mean,sub_zero]
  have uu : ∑ i ∈ S, (u i)^2 = chi p q := by
    refine sum_congr rfl fun i hi => ?_
    unfold u
    rw [div_pow,Real.sq_sqrt (p.positive i hi).le]
  have vv : ∑ i ∈ S, (v i)^2 = variance p e r s := by
    refine sum_congr rfl fun i hi => ?_
    unfold v
    rw [mul_pow,Real.sq_sqrt (p.positive i hi).le]
  have hc := sum_mul_sq_le_sq_mul_sq S u v
  rwa [uv,uu,vv] at hc

end
end Centered
#print axioms Centered.model_mean
#print axioms Centered.zero_mean
#print axioms Centered.two_laws
#print axioms Centered.gap
#print axioms Centered.second_moment
#print axioms Centered.bound
