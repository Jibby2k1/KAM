import Intact
open Real Finset
noncomputable section
namespace RowSwap

/-- One head, one channel, uniform causal attention, residual and zero feedforward. -/
def layer (f : ℝ → ℝ) (x : Fin 3 → ℝ) (t : Fin 3) :=
  block (H := Unit) (D := Unit) (fun _ _ _ => 0) (fun _ u _ => f u)
    (fun h => h () ()) (fun _ => 0) (Iic t) x t

theorem first (f : ℝ → ℝ) (x : Fin 3 → ℝ) : layer f x 0 = x 0 + f (x 0) := by
  have h : Iic (0 : Fin 3) = {0} := by decide
  norm_num [layer, h, block, head, weight, normalizer]

theorem middle (f : ℝ → ℝ) (x : Fin 3 → ℝ) :
    layer f x 1 = x 1 + (f (x 0) + f (x 1)) / 2 := by
  have h : Iic (1 : Fin 3) = {0, 1} := by decide
  norm_num [layer, h, block, head, weight, normalizer]
  ring

theorem last (f : ℝ → ℝ) (x : Fin 3 → ℝ) :
    layer f x 2 = x 2 + (f (x 0) + f (x 1) + f (x 2)) / 3 := by
  have h : Iic (2 : Fin 3) = {0, 1, 2} := by decide
  simp only [layer, h, block, head, weight, normalizer,
    sum_insert (by decide : (0 : Fin 3) ∉ ({1, 2} : Finset (Fin 3))),
    sum_pair (by decide : (1 : Fin 3) ≠ 2), exp_zero]
  ring

def exchange (x : Fin 3 → ℝ) := x ∘ Equiv.swap 0 1

theorem one_layer (f : ℝ → ℝ) (x : Fin 3 → ℝ) : layer f (exchange x) 2 = layer f x 2 :=
  block_swap _ _ _ _ x (mem_Iic.mpr (by decide : (0 : Fin 3) ≤ 2))
    (mem_Iic.mpr (by decide : (1 : Fin 3) ≤ 2)) (by decide) (by decide)

theorem two_layers (x : Fin 3 → ℝ) :
    layer id (layer id x) 2 - layer id (layer id (exchange x)) 2 = (x 0 - x 1) / 3 := by
  rw [last, last id (layer id (exchange x)), one_layer, first, first, middle, middle]
  simp only [id_eq, exchange, Function.comp_apply, Equiv.swap_apply_left,
    Equiv.swap_apply_right]
  ring

theorem two_differ {x : Fin 3 → ℝ} (h : x 0 ≠ x 1) :
    layer id (layer id x) 2 ≠ layer id (layer id (exchange x)) 2 := by
  rw [← sub_ne_zero, two_layers]
  exact div_ne_zero (sub_ne_zero.mpr h) (by norm_num)

theorem token_only (u p : Fin 3 → ℝ) :
    layer (fun a => a^2) (u + p) 2 -
      layer (fun a => a^2) (exchange u + p) 2 =
        2 * (u 0 - u 1) * (p 0 - p 1) / 3 := by
  rw [last, last]
  have h2 : Equiv.swap (0 : Fin 3) 1 2 = 2 :=
    Equiv.swap_apply_of_ne_of_ne (by decide) (by decide)
  simp only [Pi.add_apply, exchange, Function.comp_apply, Equiv.swap_apply_left,
    Equiv.swap_apply_right, h2]
  ring

end RowSwap
#print axioms RowSwap.first
#print axioms RowSwap.middle
#print axioms RowSwap.last
#print axioms RowSwap.one_layer
#print axioms RowSwap.two_layers
#print axioms RowSwap.two_differ
#print axioms RowSwap.token_only
