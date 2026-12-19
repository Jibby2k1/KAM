import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

open Finset Equiv
noncomputable section
namespace Routing

variable {I J : Type*} [Fintype I] [Fintype J]

def avg (f : I → ℝ) : ℝ := (∑ i, f i) / Fintype.card I

theorem avg_add (f g : I → ℝ) :
    avg (fun i => f i + g i) = avg f + avg g := by
  unfold avg
  rw [sum_add_distrib, add_div]

theorem avg_sub (f g : I → ℝ) :
    avg (fun i => f i - g i) = avg f - avg g := by
  unfold avg
  rw [sum_sub_distrib, sub_div]

theorem avg_mul (f : I → ℝ) (a : ℝ) :
    avg (fun i => f i * a) = avg f * a := by
  unfold avg
  rw [← sum_mul]
  ring

theorem avg_comm (f : I → J → ℝ) :
    avg (fun i => avg (f i)) = avg (fun j => avg (fun i => f i j)) := by
  simp only [avg, div_eq_mul_inv, ← sum_mul]
  rw [sum_comm]
  ring

theorem avg_le {f g : I → ℝ} (h : ∀ i, f i ≤ g i) : avg f ≤ avg g := by
  unfold avg
  exact div_le_div_of_nonneg_right (sum_le_sum (fun i _ => h i)) (by positivity)

theorem avg_nonneg {f : I → ℝ} (h : ∀ i, 0 ≤ f i) : 0 ≤ avg f := by
  unfold avg
  exact div_nonneg (sum_nonneg (fun i _ => h i)) (by positivity)

theorem avg_pos {f : I → ℝ} (h : ∀ i, 0 ≤ f i) (i : I) (hi : 0 < f i) :
    0 < avg f := by
  have hcard : 0 < Fintype.card I := Fintype.card_pos_iff.mpr ⟨i⟩
  exact div_pos (sum_pos' (fun j _ => h j) ⟨i, mem_univ _, hi⟩) (by positivity)

theorem avg_const [Nonempty I] (x : ℝ) : avg (fun _ : I => x) = x := by
  have hcard : 0 < Fintype.card I := Fintype.card_pos
  rw [avg, sum_const, card_univ, nsmul_eq_mul]
  field_simp

theorem avg_equiv (e : I ≃ I) (f : I → ℝ) :
    avg (fun i => f (e i)) = avg f := by
  unfold avg
  rw [e.sum_comp f]

/-- Enumerate all bijections by injecting into the finite set of maps. -/
noncomputable def permutations (I : Type*) [Fintype I] : Fintype (Perm I) := by
  classical
  exact Fintype.ofInjective (fun σ : Perm I => (σ : I → I))
    (fun _ _ h => Equiv.ext (congrFun h))

variable [Fintype (Perm I)]

omit [Fintype I] in
/-- Changing the destination of one position by precomposing a swap
    simply reindexes the entire permutation sum. -/
theorem exchange (i j : I) (f : I → ℝ) :
    avg (fun σ : Perm I => f (σ i)) = avg (fun σ : Perm I => f (σ j)) := by
  classical
  let e : Perm I ≃ Perm I :=
    { toFun := fun σ => (Equiv.swap j i).trans σ
      invFun := fun σ => (Equiv.swap j i).trans σ
      left_inv := by intro σ; apply Equiv.ext; intro x; simp
      right_inv := by intro σ; apply Equiv.ext; intro x; simp }
  rw [← avg_equiv e (fun σ : Perm I => f (σ j))]
  simp [e]

theorem uniform (i : I) (f : I → ℝ) :
    avg (fun σ : Perm I => f (σ i)) = avg f := by
  letI : Nonempty I := ⟨i⟩
  letI : Nonempty (Perm I) := ⟨Equiv.refl I⟩
  calc
    _ = avg (fun j : I => avg (fun σ : Perm I => f (σ j))) := by
      refine Eq.trans (avg_const (I := I) _).symm ?_
      apply congrArg avg
      funext j
      exact exchange i j f
    _ = avg (fun σ : Perm I => avg (fun j : I => f (σ j))) :=
      avg_comm (fun (j : I) (σ : Perm I) => f (σ j))
    _ = avg f := by simp_rw [avg_equiv]; exact avg_const _

theorem permutation_mean (f : I → I → ℝ) :
    avg (fun σ : Perm I => avg (fun i => f i (σ i))) =
      avg (fun i => avg (f i)) := by
  rw [avg_comm (fun σ : Perm I => fun i => f i (σ i))]
  simp_rw [uniform]

/-- Mean advantage over all permuted assignments as a mean pairwise exchange. -/
theorem reassignment (f : I → I → ℝ) :
    avg (fun i => f i i) - avg (fun σ : Perm I => avg (fun i => f i (σ i))) =
      avg (fun i => avg (fun j => (f i i + f j j) - (f i j + f j i))) / 2 := by
  rw [permutation_mean]
  have hx (i : I) :
      avg (fun j => (f i i + f j j) - (f i j + f j i)) =
        (f i i + avg (fun j => f j j)) - (avg (f i) + avg (fun j => f j i)) := by
    letI : Nonempty I := ⟨i⟩
    rw [avg_sub, avg_add, avg_add, avg_const]
  simp_rw [hx]
  rcases isEmpty_or_nonempty I with h|h
  · simp [avg]
  · rw [avg_sub, avg_add, avg_add, avg_const, ← avg_comm f]
    ring

end Routing

#print axioms Routing.avg_add
#print axioms Routing.avg_sub
#print axioms Routing.avg_mul
#print axioms Routing.avg_comm
#print axioms Routing.avg_le
#print axioms Routing.avg_nonneg
#print axioms Routing.avg_pos
#print axioms Routing.avg_const
#print axioms Routing.avg_equiv
#print axioms Routing.exchange
#print axioms Routing.uniform
#print axioms Routing.permutation_mean
#print axioms Routing.reassignment
