import Temperature

noncomputable section
namespace Frozen
open Finset

variable {C V D : Type} [Fintype D]
variable (h : C → D → ℝ) (W U : V → D → ℝ) (b c : V → ℝ) (t : ℝ)

def head (x : C) (v : V) := b v + ∑ i, W v i * h x i

def normalize (gain shift : D → ℝ) (x : C) (i : D) := gain i * h x i + shift i

def slope (gain : D → ℝ) (v : V) (i : D) := W v i * gain i

def intercept (shift : D → ℝ) (v : V) := b v + ∑ i, W v i * shift i

theorem fold_norm (gain shift : D → ℝ) :
    head (normalize h gain shift) W b = head h (slope W gain) (intercept W b shift) := by
  funext x v
  simp only [head, normalize, slope, intercept, mul_add, sum_add_distrib, mul_assoc]
  ring

theorem difference (x x₀ : C) (u v : V) :
    gap (head h W b) x u v - gap (head h W b) x₀ u v =
    ∑ i, (W u i - W v i) * (h x i - h x₀ i) := by
  simp only [gap, head, sub_mul, mul_sub, sum_sub_distrib]
  ring

variable [Fintype C] (w : C → ℝ)

theorem mean_head (hw : ∑ x, w x = 1) (v : V) :
    avg w (head h W b) v = b v + ∑ i, W v i * avg w h i := by
  simp only [avg, head, mul_add, sum_add_distrib, mul_sum]
  rw [← sum_mul, hw, one_mul, sum_comm]
  congr 1
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro x _
  ring

theorem mean_edit (hw : ∑ x, w x = 1) (v : V) :
    avg w (diff (head h W b) (head h U c) t) v =
      b v - t * c v + ∑ i, (W v i - t * U v i) * avg w h i := by
  rw [avg_diff, mean_head h W b w hw, mean_head h U c w hw]
  simp only [sub_mul, sum_sub_distrib, mul_assoc, ← mul_sum]
  ring

variable [Fintype V] [Nonempty V]

omit [Fintype C] in
theorem affine_recovery (x₀ : C) :
    (∃ d : V → ℝ, ∀ x,
      prob (head h W b x) = prob (edit (head h U c) t d x)) ↔
    ∀ x u v, (∑ i, ((W u i - W v i) - t * (U u i - U v i)) *
      (h x i - h x₀ i)) = 0 := by
  rw [repairable_iff _ _ _ x₀]
  simp only [difference, sub_mul, sum_sub_distrib, mul_assoc, ← mul_sum, sub_eq_zero]

#print axioms fold_norm
#print axioms difference
#print axioms mean_head
#print axioms mean_edit
#print axioms affine_recovery

end Frozen
