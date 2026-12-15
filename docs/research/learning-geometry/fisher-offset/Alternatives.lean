import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Alternatives
open Finset
variable {ι : Type} [DecidableEq ι] (s : Finset ι) (p x z : ι → ℝ) (t : ι)
noncomputable def err (a b c : ℝ) :=
  ∑ i ∈ s, p i * (x i - a - b*z i - (if i=t then c else 0))^2
theorem split (ht : t ∈ s) (a b c : ℝ) :
    err s p x z t a b c =
    (∑ i ∈ s.erase t, p i * (x i - a - b*z i)^2) +
    p t * (x t - a - b*z t - c)^2 := by
  unfold err
  rw [← sum_erase_add _ _ ht]
  congr 1
  · apply sum_congr rfl
    intro i hi
    simp [(mem_erase.mp hi).1]
  · simp
theorem eliminate (ht : t ∈ s) (a b : ℝ) :
    err s p x z t a b (x t - a - b*z t) =
    ∑ i ∈ s.erase t, p i * (x i - a - b*z i)^2 := by
  rw [split s p x z t ht]
  simp
theorem unique (ht : t ∈ s) (hp : 0 < p t) (a b c : ℝ)
    (h : err s p x z t a b c ≤ err s p x z t a b (x t - a - b*z t)) :
    c = x t - a - b*z t := by
  rw [eliminate s p x z t ht, split s p x z t ht] at h
  by_contra hn
  have e := mul_pos hp (sq_pos_of_ne_zero (sub_ne_zero.mpr (Ne.symm hn)))
  linarith
end Alternatives
#print axioms Alternatives.split
#print axioms Alternatives.eliminate
#print axioms Alternatives.unique
