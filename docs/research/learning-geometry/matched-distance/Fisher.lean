import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Fisher
variable {ι : Type} [Fintype ι]
noncomputable section

def avg (p v : ι → ℝ) := ∑ i, p i * v i
def centered (p v : ι → ℝ) (y : ι) := avg p v - v y
def energy (p v : ι → ℝ) := ∑ i, p i * (centered p v i)^2
def unit (p v : ι → ℝ) (s : ℝ) (y : ι) := centered p v y / s

theorem affine (p v : ι → ℝ) (hp : ∑ i, p i = 1) (a b : ℝ) (y : ι) :
    centered p (fun i => a * v i + b) y = a * centered p v y := by
  have aux : (∑ i, p i * (a * v i)) = a * avg p v := by
    unfold avg
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  unfold centered avg
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hp, aux]
  unfold avg
  ring

private lemma divsum (f : ι → ℝ) (s : ℝ) :
    (∑ i, f i / s) = (∑ i, f i) / s := by
  simp only [div_eq_mul_inv, Finset.sum_mul]

theorem zero_mean (p v : ι → ℝ) (hp : ∑ i, p i = 1) (s : ℝ) :
    avg p (unit p v s) = 0 := by
  unfold avg unit centered
  simp only [← mul_div_assoc, divsum, mul_sub, Finset.sum_sub_distrib,
    ← Finset.sum_mul, hp, one_mul]
  unfold avg
  ring

theorem unit_energy (p v : ι → ℝ) (s : ℝ) (hs : s ≠ 0) (h : energy p v = s^2) :
    (∑ i, p i * (unit p v s i)^2) = 1 := by
  unfold unit
  simp only [div_pow, ← mul_div_assoc, divsum]
  change energy p v / s^2 = 1
  rw [h, div_self (pow_ne_zero 2 hs)]

theorem scale_free (p v : ι → ℝ) (hp : ∑ i, p i = 1) (a b s : ℝ)
    (ha : 0 < a) (y : ι) :
    unit p (fun i => a * v i + b) (a*s) y = unit p v s y := by
  unfold unit
  rw [affine p v hp, mul_div_mul_left _ _ ha.ne']
end
end Fisher
#print axioms Fisher.affine
#print axioms Fisher.zero_mean
#print axioms Fisher.unit_energy
#print axioms Fisher.scale_free
