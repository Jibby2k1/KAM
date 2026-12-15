import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Alignment
open Real
variable {ι : Type} (s : Finset ι) (p q r x : ι → ℝ)
noncomputable def divergence (u v : ι → ℝ) :=
  ∑ i ∈ s, u i * (log (u i) - log (v i))
theorem gap (hp : ∑ i ∈ s, p i = 1)
    (a c : ℝ) (h : ∀ i ∈ s, log (q i) - log (r i) = a * x i + c) :
    divergence s p r - divergence s p q =
      a * (∑ i ∈ s, p i * x i) + c := by
  have e : divergence s p r - divergence s p q =
      a * (∑ i ∈ s, p i * x i) + c * (∑ i ∈ s, p i) := by
    unfold divergence
    rw [← Finset.sum_sub_distrib, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [show log (q i) = log (r i) + a * x i + c by linarith [h i hi]]
    ring
  rwa [hp, mul_one] at e

theorem observed (hp : ∑ i ∈ s, p i = 1)
    (a c : ℝ) (h : ∀ i ∈ s, log (q i) - log (r i) = a * x i + c)
    (j : ι) (hj : j ∈ s) :
    log (q j) - log (r j) =
      (divergence s p r - divergence s p q) +
      a * (x j - ∑ i ∈ s, p i * x i) := by
  rw [gap s p q r x hp a c h, h j hj]
  ring

theorem reversal (hp : ∑ i ∈ s, p i = 1)
    (a c : ℝ) (h : ∀ i ∈ s, log (q i) - log (r i) = a * x i + c)
    (j : ι) (hj : j ∈ s) :
    log (r j) > log (q j) ↔
    a * ((∑ i ∈ s, p i * x i) - x j) >
    divergence s p r - divergence s p q := by
  have e := observed s p q r x hp a c h j hj
  constructor <;> intro u <;> linarith

theorem vanishes (hp : ∑ i ∈ s, p i = 1) (a : ℝ) :
    (∑ j ∈ s, p j * (a * (x j - ∑ i ∈ s, p i * x i))) = 0 := by
  let m := ∑ i ∈ s, p i * x i
  calc
    _ = a * (∑ j ∈ s, p j * x j) - (a*m) * ∑ j ∈ s, p j := by
      have k : (a*m) * (∑ j ∈ s, p j) = ∑ j ∈ s, (a*m) * p j := by rw [Finset.mul_sum]
      rw [k, Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.mul_sum]
      ring
    _ = 0 := by rw [hp]; unfold m; ring
#print axioms gap
#print axioms observed
#print axioms reversal
#print axioms vanishes
end Alignment
