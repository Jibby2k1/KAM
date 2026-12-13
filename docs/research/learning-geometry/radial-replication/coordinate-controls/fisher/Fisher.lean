import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
open Finset
namespace OutputSensitivity
noncomputable section
structure Law (ι : Type) where
  S : Finset ι
  p : ι → ℝ
  positive : ∀ i ∈ S, 0 ≤ p i
  unit : ∑ i ∈ S, p i = 1

variable {ι : Type} (d : Law ι) (v : ι → ℝ)
def mean := ∑ i ∈ d.S, d.p i * v i
def moment := ∑ i ∈ d.S, d.p i * (v i)^2
def variance := ∑ i ∈ d.S, d.p i * (v i - mean d v)^2
def pair := ∑ i ∈ d.S, ∑ j ∈ d.S, d.p i * d.p j * (v i - v j)^2
def target (i : ι) := mean d v - v i

theorem center (b : ℝ) :
    ∑ i ∈ d.S, d.p i * (v i - b)^2 =
      moment d v - 2*b*mean d v + b^2 := by
  calc
    _ = ∑ i ∈ d.S, (d.p i*(v i)^2 - 2*b*(d.p i * v i) + b^2*d.p i) :=
      sum_congr rfl fun _ _ => by ring
    _ = _ := by
      rw [sum_add_distrib,sum_sub_distrib,← mul_sum,← mul_sum,d.unit]
      unfold mean moment
      ring

theorem moment_form : variance d v = moment d v - (mean d v)^2 := by
  unfold variance
  rw [center]
  ring

theorem pairwise : variance d v = pair d v / 2 := by
  have row (i : ι) : (∑ j ∈ d.S, d.p i * d.p j * (v i - v j)^2) =
      d.p i * (moment d v - 2*v i*mean d v + (v i)^2) := by
    rw [← center,mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  have hp : pair d v = moment d v - (2*mean d v)*mean d v + moment d v := by
    calc
      _ = ∑ i ∈ d.S, (moment d v*d.p i - (2*mean d v)*(d.p i*v i) + d.p i*(v i)^2) := by
        unfold pair
        exact sum_congr rfl fun i _ => (row i).trans (by ring)
      _ = _ := by
        rw [sum_add_distrib,sum_sub_distrib,← mul_sum,← mul_sum,d.unit]
        unfold mean moment
        ring
  rw [hp,moment_form]
  ring

theorem affine (a b : ℝ) :
    variance d (fun i => a*v i+b) = a^2*variance d v := by
  rw [pairwise,pairwise d v]
  unfold pair
  rw [← mul_div_assoc,mul_sum]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun _ _ => by ring

theorem shift (b : ℝ) : variance d (fun i => v i+b) = variance d v := by
  simpa using affine d v 1 b

theorem reversal : variance d (fun i => -v i) = variance d v ∧
    ∀ i, target d (fun j => -v j) i = -target d v i := by
  constructor
  · simpa using affine d v (-1) 0
  · intro i
    unfold target mean
    simp only [mul_neg,sum_neg_distrib]
    ring

theorem nonnegative : 0 ≤ variance d v :=
  sum_nonneg fun i hi => mul_nonneg (d.positive i hi) (sq_nonneg _)

theorem null_iff :
    variance d v = 0 ↔ ∃ c : ℝ, ∀ i ∈ d.S, 0 < d.p i → v i = c := by
  constructor
  · intro h
    refine ⟨mean d v,fun i hi hp => ?_⟩
    have hn (j : ι) (hj : j ∈ d.S) :
        0 ≤ d.p j * (v j - mean d v)^2 :=
      mul_nonneg (d.positive j hj) (sq_nonneg _)
    have he := (mul_eq_zero.mp ((sum_eq_zero_iff_of_nonneg hn).mp h i hi)).resolve_left hp.ne'
    nlinarith
  · rintro ⟨c,hc⟩
    rw [pairwise]
    suffices pair d v = 0 by simp [this]
    refine sum_eq_zero fun i hi => sum_eq_zero fun j hj => ?_
    rcases (d.positive i hi).eq_or_lt with he|he
    · rw [← he,zero_mul,zero_mul]
    rcases (d.positive j hj).eq_or_lt with hf|hf
    · rw [← hf,mul_zero,zero_mul]
    simp [hc i hi he,hc j hj hf]

theorem target_bound (y : ι) (hy : y ∈ d.S) (hp : d.p y < 1) :
    d.p y * (target d v y)^2 ≤ (1-d.p y)*variance d v := by
  have h (b : ℝ) : d.p y * (v y - b)^2 ≤ variance d v + (mean d v - b)^2 := by
    have hs := single_le_sum (s:=d.S)
      (f:=fun i => d.p i * (v i - b)^2)
      (fun i hi => mul_nonneg (d.positive i hi) (sq_nonneg _)) hy
    rw [center] at hs
    rw [moment_form]
    linarith
  have pos := sub_pos.mpr hp
  have hs := mul_le_mul_of_nonneg_left
    (h ((mean d v-d.p y*v y)/(1-d.p y))) (sq_nonneg (1-d.p y))
  apply le_of_mul_le_mul_left _ pos
  unfold target
  field_simp at hs
  linarith

theorem score_square :
    (∑ i ∈ d.S, d.p i * (target d v i)^2) = variance d v := by
  unfold target variance
  exact sum_congr rfl fun _ _ => by ring

end
end OutputSensitivity
#print axioms OutputSensitivity.center
#print axioms OutputSensitivity.moment_form
#print axioms OutputSensitivity.pairwise
#print axioms OutputSensitivity.affine
#print axioms OutputSensitivity.shift
#print axioms OutputSensitivity.reversal
#print axioms OutputSensitivity.nonnegative
#print axioms OutputSensitivity.null_iff
#print axioms OutputSensitivity.target_bound
#print axioms OutputSensitivity.score_square
