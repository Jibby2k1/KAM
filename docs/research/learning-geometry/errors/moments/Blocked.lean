import Gram

noncomputable section
namespace Moments
open Finset
variable {I F S : Type} [Fintype I] [Fintype F] [DecidableEq S]

def denominator (s : I → S) (w : I → ℝ) :=
  ∑ i, ∑ j, if s i = s j then 0 else w i * w j

def estimate (s : I → S) (w r : I → ℝ) (φ : I → F → ℝ) :=
  cross s w r φ / denominator s w

theorem denominator_identity [Fintype S] (s : I → S) (w : I → ℝ) :
    denominator s w = (∑ i, w i) ^ 2 - ∑ c, (∑ i, restrict s w c i) ^ 2 := by
  simpa [cross, denominator, kernel, moment, Fintype.sum_unique] using
    blocked_identity s w (fun _ => 1) (fun (_ : I) (_ : Unit) => (1 : ℝ))

theorem denominator_positive (s : I → S) (w : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    {a b : I} (ha : 0 < w a) (hb : 0 < w b) (hab : s a ≠ s b) :
    0 < denominator s w := by
  have nn (i j : I) : 0 ≤ if s i = s j then 0 else w i * w j := by
    split
    · exact le_rfl
    · exact mul_nonneg (hw i) (hw j)
  unfold denominator
  apply sum_pos' (fun i _ => sum_nonneg fun j _ => nn i j)
  refine ⟨a, mem_univ _, ?_⟩
  apply sum_pos' (fun j _ => nn a j)
  refine ⟨b, mem_univ _, ?_⟩
  rw [if_neg hab]
  exact mul_pos ha hb

/-- Two observations with opposite residuals, equally weighted, one per source. -/
theorem negative_example :
    let w := fun _ : Bool => (1 / 2 : ℝ)
    let r := fun b : Bool => if b then (1 / 2 : ℝ) else -(1 / 2 : ℝ)
    let φ := fun (_ : Bool) (_ : Unit) => (1 : ℝ)
    quadratic w r φ = 0 ∧ cross id w r φ = -(1 / 8 : ℝ) ∧
      denominator id w = 1 / 2 ∧ estimate id w r φ = -(1 / 4 : ℝ) := by
  norm_num [quadratic, cross, estimate, denominator, kernel, Fintype.sum_bool,
    Fintype.sum_unique]

#print axioms denominator_identity
#print axioms denominator_positive
#print axioms negative_example

end Moments
