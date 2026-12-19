import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

open Real Finset
noncomputable section
namespace RowSwap
variable {I X H D : Type*}

/-- A shared similarity includes any pointwise query/key preprocessing. -/
def normalizer (s : X → X → ℝ) (A : Finset I) (x : I → X) (t : I) :=
  ∑ i ∈ A, exp (s (x t) (x i))

/-- Weights are evaluated only on the allowed set by the head below. -/
def weight (s : X → X → ℝ) (A : Finset I) (x : I → X) (t i : I) :=
  exp (s (x t) (x i)) / normalizer s A x t

def head (s : X → X → ℝ) (v : X → D → ℝ) (A : Finset I) (x : I → X) (t : I) (d : D) :=
  ∑ i ∈ A, weight s A x t i * v (x i) d

def block [Add X] (s : H → X → X → ℝ) (v : H → X → D → ℝ)
    (out : (H → D → ℝ) → X) (ff : X → X) (A : Finset I) (x : I → X) (t : I) :=
  let r := x t + out (fun h => head (s h) (v h) A x t)
  r + ff r

variable {A : Finset I} {t : I} {σ : Equiv.Perm I}

theorem normalizer_pos (s : X → X → ℝ) (x : I → X) (h : A.Nonempty) (t : I) :
    0 < normalizer s A x t := sum_pos (fun _ _ => exp_pos _) h

theorem weight_sum (s : X → X → ℝ) (x : I → X) (h : A.Nonempty) (t : I) :
    ∑ i ∈ A, weight s A x t i = 1 := by
  simp only [weight, div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ (normalizer_pos s x h t).ne'

theorem pointwise {Y : Type*} (f : X → Y) (x : I → X) (σ : Equiv.Perm I) :
    (fun i => f ((x ∘ σ) i)) = (fun i => f (x i)) ∘ σ := rfl

theorem intact [Add X] (token position : I → X) (σ : Equiv.Perm I) :
    (fun i => (token ∘ σ) i + (position ∘ σ) i) =
      (fun i => token i + position i) ∘ σ := rfl

theorem normalized_reindex (s : X → X → ℝ) (x : I → X)
    (hA : {i | σ i ≠ i} ⊆ (A : Set I)) (ht : σ t = t) :
    normalizer s A (x ∘ σ) t = normalizer s A x t := by
  simp only [normalizer, Function.comp_apply, ht]
  exact Equiv.Perm.sum_comp σ A (fun i => exp (s (x t) (x i))) hA

theorem weight_reindex (s : X → X → ℝ) (x : I → X) (i : I)
    (hA : {i | σ i ≠ i} ⊆ (A : Set I)) (ht : σ t = t) :
    weight s A (x ∘ σ) t i = weight s A x t (σ i) := by
  rw [weight, weight, normalized_reindex s x hA ht]
  simp only [Function.comp_apply, ht]

theorem head_fixed (s : X → X → ℝ) (v : X → D → ℝ) (x : I → X)
    (hA : {i | σ i ≠ i} ⊆ (A : Set I)) (ht : σ t = t) :
    head s v A (x ∘ σ) t = head s v A x t := by
  funext d
  simp only [head, weight_reindex s x _ hA ht, Function.comp_apply]
  exact Equiv.Perm.sum_comp σ A (fun i => weight s A x t i * v (x i) d) hA

variable [Add X] (s : H → X → X → ℝ) (v : H → X → D → ℝ)
    (out : (H → D → ℝ) → X) (ff : X → X)

theorem block_fixed (x : I → X) (hA : {i | σ i ≠ i} ⊆ (A : Set I)) (ht : σ t = t) :
    block s v out ff A (x ∘ σ) t = block s v out ff A x t := by
  simp only [block, head_fixed _ _ x hA ht, Function.comp_apply, ht]

variable [DecidableEq I] {i j : I}

theorem swap_support (hi : i ∈ A) (hj : j ∈ A) :
    {k | Equiv.swap i j k ≠ k} ⊆ (A : Set I) := by
  intro k hk
  by_cases hki : k = i
  · exact hki.symm ▸ hi
  by_cases hkj : k = j
  · exact hkj.symm ▸ hj
  exact (hk (Equiv.swap_apply_of_ne_of_ne hki hkj)).elim

theorem block_swap (x : I → X) (hi : i ∈ A) (hj : j ∈ A) (hti : t ≠ i) (htj : t ≠ j) :
    block s v out ff A (x ∘ Equiv.swap i j) t = block s v out ff A x t :=
  block_fixed s v out ff x (swap_support hi hj) (Equiv.swap_apply_of_ne_of_ne hti htj)

theorem causal_swap [PartialOrder I] [LocallyFiniteOrderBot I]
    (token position : I → X) (hi : i < t) (hj : j < t) :
    block s v out ff (Iic t)
      (fun k => token (Equiv.swap i j k) + position (Equiv.swap i j k)) t =
    block s v out ff (Iic t) (fun k => token k + position k) t :=
  block_swap s v out ff (fun k => token k + position k) (mem_Iic.mpr hi.le)
    (mem_Iic.mpr hj.le) hi.ne' hj.ne'

end RowSwap
#print axioms RowSwap.normalizer_pos
#print axioms RowSwap.weight_sum
#print axioms RowSwap.pointwise
#print axioms RowSwap.intact
#print axioms RowSwap.normalized_reindex
#print axioms RowSwap.weight_reindex
#print axioms RowSwap.head_fixed
#print axioms RowSwap.block_fixed
#print axioms RowSwap.swap_support
#print axioms RowSwap.block_swap
#print axioms RowSwap.causal_swap
