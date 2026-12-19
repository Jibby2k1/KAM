import Corners

open Finset
noncomputable section
namespace Axis
variable {I D T V : Type*}

def error (s : Finset I) (x : I → ℝ) (m : ℝ) := ∑ i ∈ s, (x i - m)^2

theorem total (s : Finset I) (x : I → ℝ) :
    ∑ i ∈ s, x i = (s.card : ℝ) * mean s x := by
  rcases s.eq_empty_or_nonempty with rfl | h
  · simp
  · have e : (0 : ℝ) < s.card := by exact_mod_cast card_pos.mpr h
    unfold mean
    field_simp

theorem least_squares (s : Finset I) (x : I → ℝ) (m : ℝ) :
    error s x m = error s x (mean s x) + (s.card : ℝ) * (m - mean s x)^2 := by
  have e (i : I) : (x i - m)^2 =
      (x i - mean s x)^2 + ((m^2 - (mean s x)^2) - x i * (2 * (m - mean s x))) := by
    ring
  unfold error
  rw [sum_congr rfl (fun i _ => e i)]
  rw [sum_add_distrib, sum_sub_distrib, sum_const, nsmul_eq_mul, ← sum_mul, total s x]
  ring

theorem strict (s : Finset I) (x : I → ℝ) (h : s.Nonempty) (m : ℝ)
    (hm : m ≠ mean s x) : error s x (mean s x) < error s x m := by
  have e : (0 : ℝ) < s.card := by exact_mod_cast card_pos.mpr h
  rw [least_squares s x m]
  exact lt_add_of_pos_right _ (mul_pos e (sq_pos_of_ne_zero (sub_ne_zero.mpr hm)))

theorem held_cell (s : Finset I) (x : I → ℝ) (globalFit tokenFit : ℝ) :
    error s x globalFit - error s x tokenFit =
      s.card * ((globalFit - mean s x)^2 - (tokenFit - mean s x)^2) := by
  rw [least_squares s x globalFit, least_squares s x tokenFit]
  ring

variable [Fintype D]

theorem change_size (v z : D → ℝ) (hv : dot v v = 1) (m : ℝ) :
    dot (A v z m) (A v z m) = (m - dot v z)^2 := by
  rw [A, dot_times, symmetric (times _ v) v, dot_times, hv]
  ring

/-- The output metric can be singular along the chosen direction. -/
theorem output_size [Fintype V] (v z : D → ℝ) (W : V → D → ℝ) (b : V → ℝ) (m : ℝ) :
    (∑ j, (logit (W j) (b j) (z + A v z m) - logit (W j) (b j) z)^2) =
      (m - dot v z)^2 * ∑ j, (dot (W j) v)^2 := by
  rw [mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [offset, A, dot_times, mul_pow]

variable [Fintype T] [DecidableEq T]

def cell (s : Finset I) (key : I → T) (t : T) := s.filter (fun i => key i = t)
def lookup (s : Finset I) (key : I → T) (x : I → ℝ) (t : T) :=
  if (cell s key t).card = 0 then mean s x else mean (cell s key t) x

def byKey (s : Finset I) (key : I → T) (x : I → ℝ) (u : T → ℝ) :=
  ∑ i ∈ s, (x i - u (key i))^2

theorem cellwise (s : Finset I) (key : I → T) (x : I → ℝ) (u : T → ℝ) :
    byKey s key x u = ∑ t, error (cell s key t) x (u t) := by
  simp only [error, cell, sum_filter]
  rw [sum_comm]
  simp [byKey]

/-- Exactly the finite change in coefficient error for any other lookup.
    Empty cells are assigned the fallback and contribute zero to fit cost. -/
theorem key_penalty (s : Finset I) (key : I → T) (x : I → ℝ) (u : T → ℝ) :
    byKey s key x u - byKey s key x (lookup s key x) =
      ∑ t, (cell s key t).card * (u t - lookup s key x t)^2 := by
  rw [cellwise, cellwise, ← sum_sub_distrib]
  apply sum_congr rfl
  intro t _
  by_cases h : (cell s key t).card = 0
  · simp [error, card_eq_zero.mp h]
  · rw [lookup, if_neg h, least_squares _ _ (u t)]
    ring

theorem key_optimal (s : Finset I) (key : I → T) (x : I → ℝ) (u : T → ℝ) :
    byKey s key x (lookup s key x) ≤ byKey s key x u := by
  rw [← sub_nonneg, key_penalty]
  exact sum_nonneg (fun _ _ => mul_nonneg (by positivity) (sq_nonneg _))

theorem key_strict (s : Finset I) (key : I → T) (x : I → ℝ) (u : T → ℝ) (t : T)
    (h : (cell s key t).Nonempty) (hu : u t ≠ lookup s key x t) :
    byKey s key x (lookup s key x) < byKey s key x u := by
  have e : (0 : ℝ) < (cell s key t).card := by exact_mod_cast card_pos.mpr h
  rw [← sub_pos, key_penalty]
  exact sum_pos' (fun _ _ => mul_nonneg (by positivity) (sq_nonneg _))
    ⟨t, mem_univ _, mul_pos e (sq_pos_of_ne_zero (sub_ne_zero.mpr hu))⟩

/-- Test cells need not have the same means as fit cells. -/
theorem held_keys (s : Finset I) (key : I → T) (x : I → ℝ)
    (globalFit : ℝ) (u : T → ℝ) :
    error s x globalFit - byKey s key x u =
      ∑ t, (cell s key t).card *
        ((globalFit - mean (cell s key t) x)^2 - (u t - mean (cell s key t) x)^2) := by
  change byKey s key x (fun _ => globalFit) - byKey s key x u = _
  rw [cellwise, cellwise, ← sum_sub_distrib]
  exact sum_congr rfl fun _ _ => held_cell _ _ _ _

end Axis
#print axioms Axis.total
#print axioms Axis.least_squares
#print axioms Axis.strict
#print axioms Axis.held_cell
#print axioms Axis.change_size
#print axioms Axis.output_size
#print axioms Axis.cellwise
#print axioms Axis.key_penalty
#print axioms Axis.key_optimal
#print axioms Axis.key_strict
#print axioms Axis.held_keys
