import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace KAM.PositiveRankOneLogistic

open scoped BigOperators

noncomputable def loss (t : ℝ) : ℝ := Real.log (1 + Real.exp (-t))

noncomputable def logisticPush (t : ℝ) : ℝ := 1 / (1 + Real.exp t)

theorem logisticPush_pos (t : ℝ) : 0 < logisticPush t := by
  exact div_pos zero_lt_one (by linarith [Real.exp_pos t])

theorem logistic_derivative (t : ℝ) : HasDerivAt loss (-logisticPush t) t := by
  have h : HasDerivAt (fun z : ℝ => Real.exp (-z)) (-(Real.exp (-t))) t := by
    simpa [Function.comp_def] using (Real.hasDerivAt_exp (-t)).comp t ((hasDerivAt_id' t).neg)
  have formula := (h.const_add 1).log (by linarith [Real.exp_pos (-t)])
  convert formula using 1
  unfold logisticPush
  rw [Real.exp_neg]
  have he : Real.exp t ≠ 0 := ne_of_gt (Real.exp_pos t)
  have hp : 1 + Real.exp t ≠ 0 := by linarith [Real.exp_pos t]
  have hi : 1 + (Real.exp t)⁻¹ ≠ 0 := by linarith [inv_pos.mpr (Real.exp_pos t)]
  field_simp [he, hp, hi]
  ring

section Coordinates

variable {I J : Type*}

noncomputable def push (s : Finset J) (w v : J → ℝ) (t : ℝ) : ℝ :=
  ∑ j ∈ s, w j * v j * logisticPush (t * v j)

noncomputable def rowLoss (s : Finset J) (w v : J → ℝ) (ridge t : ℝ) : ℝ :=
  (∑ j ∈ s, w j * loss (t * v j)) + (ridge / 2) * t ^ 2

theorem row_derivative (s : Finset J) (w v : J → ℝ) (ridge t : ℝ) :
    HasDerivAt (rowLoss s w v ridge) (ridge * t - push s w v t) t := by
  have ht (j : J) : HasDerivAt (fun x => w j * loss (x * v j))
      (-(w j * v j * logisticPush (t * v j))) t := by
    have hl := (logistic_derivative (t * v j)).comp t ((hasDerivAt_id' t).mul_const (v j))
    convert hl.const_mul (w j) using 1
    ring
  have hs := HasDerivAt.fun_sum (u := s) (fun j _ => ht j)
  have hr : HasDerivAt (fun x => (ridge / 2) * x ^ 2) (ridge * t) t := by
    convert ((hasDerivAt_id' t).pow 2).const_mul (ridge / 2) using 1
    ring
  have algebra : ridge * t - push s w v t = (∑ j ∈ s, -(w j * v j * logisticPush (t * v j))) + ridge * t := by
    simp only [push, Finset.sum_neg_distrib]
    ring
  rw [algebra]
  exact hs.add hr

variable [Fintype I] [Fintype J]

noncomputable def objective (w : I → J → ℝ) (ridge : ℝ) (u : I → ℝ) (v : J → ℝ) : ℝ :=
  (∑ i, rowLoss Finset.univ (w i) v ridge (u i)) + (ridge / 2) * (∑ j, (v j)^2)

theorem objective_transpose (w : I → J → ℝ) (ridge : ℝ) (u : I → ℝ) (v : J → ℝ) :
    objective w ridge u v = objective (fun j i => w i j) ridge v u := by
  simp only [objective, rowLoss, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hs : (∑ i, ∑ j, w i j * loss (u i * v j)) = ∑ j, ∑ i, w i j * loss (v j * u i) := by
    rw [Finset.sum_comm]
    simp only [mul_comm (u _)]
  rw [hs]
  ring

theorem objective_left_derivative [DecidableEq I]
    (w : I → J → ℝ) (ridge : ℝ) (u : I → ℝ) (v : J → ℝ) (i : I) :
    HasDerivAt (fun t => objective w ridge (Function.update u i t) v)
      (ridge * u i - push Finset.univ (w i) v (u i)) (u i) := by
  let c := (∑ l ∈ Finset.univ.erase i, rowLoss Finset.univ (w l) v ridge (u l)) +
    (ridge/2) * (∑ j, (v j)^2)
  have h (t : ℝ) : objective w ridge (Function.update u i t) v = rowLoss Finset.univ (w i) v ridge t + c := by
    unfold objective
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i), Function.update_self]
    have ho : (∑ l ∈ Finset.univ.erase i, rowLoss Finset.univ (w l) v ridge (Function.update u i t l)) =
        ∑ l ∈ Finset.univ.erase i, rowLoss Finset.univ (w l) v ridge (u l) := by
      refine Finset.sum_congr rfl ?_
      intro j hj
      rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
    rw [ho]
    unfold c
    ring
  simpa only [h] using (row_derivative Finset.univ (w i) v ridge (u i)).add_const c

theorem objective_right_derivative [DecidableEq J]
    (w : I → J → ℝ) (ridge : ℝ) (u : I → ℝ) (v : J → ℝ) (j : J) :
    HasDerivAt (fun t => objective w ridge u (Function.update v j t))
      (ridge * v j - push Finset.univ (fun i => w i j) u (v j)) (v j) := by
  rw [show (fun t => objective w ridge u (Function.update v j t)) =
      fun t => objective (fun j i => w i j) ridge (Function.update v j t) u from
    funext fun t => objective_transpose w ridge u (Function.update v j t)]
  exact objective_left_derivative (fun j i => w i j) ridge v u j

noncomputable def step (w : I → J → ℝ) (η ridge : ℝ) (u : I → ℝ) (v : J → ℝ) :
    (I → ℝ) × (J → ℝ) :=
  (fun i => (1-η*ridge)*(u i) + η * push Finset.univ (w i) v (u i),
   fun j => (1-η*ridge)*(v j) + η * push Finset.univ (fun i => w i j) u (v j))

theorem step_is_simultaneous_gradient [DecidableEq I] [DecidableEq J]
    (w : I → J → ℝ) (η ridge : ℝ) (u : I → ℝ) (v : J → ℝ) :
    step w η ridge u v =
      (fun i => u i - η * deriv (fun t => objective w ridge (Function.update u i t) v) (u i),
       fun j => v j - η * deriv (fun t => objective w ridge u (Function.update v j t)) (v j)) := by
  apply Prod.ext
  · funext i
    simp only [step]
    rw [(objective_left_derivative w ridge u v i).deriv]
    ring
  · funext j
    simp only [step]
    rw [(objective_right_derivative w ridge u v j).deriv]
    ring

end Coordinates

section Dynamics

variable {I J : Type*}

theorem push_nonneg (s : Finset J) (w v : J → ℝ) (t : ℝ)
    (positiveW : ∀ j ∈ s, 0 ≤ w j) (positiveV : ∀ j ∈ s, 0 ≤ v j) :
    0 ≤ push s w v t := by
  apply Finset.sum_nonneg
  intro j hj
  exact mul_nonneg (mul_nonneg (positiveW j hj) (positiveV j hj)) (logisticPush_pos _).le

variable [Fintype I] [Fintype J]

theorem step_preserves_positive_factors
    (w : I → J → ℝ) (η ridge : ℝ) (u : I → ℝ) (v : J → ℝ)
    (w₀ : ∀ i j, 0 ≤ w i j) (u₀ : ∀ i, 0 < u i) (v₀ : ∀ j, 0 < v j)
    (nonnegStep : 0 ≤ η) (stableDecay : η*ridge < 1) :
    (∀ i, 0 < (step w η ridge u v).1 i) ∧ (∀ j, 0 < (step w η ridge u v).2 j) := by
  have c : 0 < 1-η*ridge := sub_pos.mpr stableDecay
  constructor
  · intro i
    exact add_pos_of_pos_of_nonneg (mul_pos c (u₀ i))
      (mul_nonneg nonnegStep (push_nonneg Finset.univ (w i) v (u i) (fun j _ => w₀ i j) (fun j _ => (v₀ j).le)))
  · intro j
    exact add_pos_of_pos_of_nonneg (mul_pos c (v₀ j))
      (mul_nonneg nonnegStep (push_nonneg Finset.univ (fun i => w i j) u (v j) (fun i _ => w₀ i j) (fun i _ => (u₀ i).le)))

theorem iteration_preserves_positive_factors
    (w : I → J → ℝ) (η ridge : ℝ) (u : I → ℝ) (v : J → ℝ) (n : ℕ)
    (w₀ : ∀ i j, 0 ≤ w i j) (u₀ : ∀ i, 0 < u i) (v₀ : ∀ j, 0 < v j)
    (nonnegStep : 0 ≤ η) (stableDecay : η*ridge < 1) :
    let pair := (fun x : (I → ℝ) × (J → ℝ) => step w η ridge x.1 x.2)^[n] (u,v)
    (∀ i, 0 < pair.1 i) ∧ (∀ j, 0 < pair.2 j) := by
  induction n with
  | zero => exact ⟨u₀,v₀⟩
  | succ n ih =>
    dsimp only at ih ⊢
    rw [Function.iterate_succ_apply']
    exact step_preserves_positive_factors w η ridge _ _ w₀ ih.1 ih.2 nonnegStep stableDecay

theorem zero_pair_stationary (w : I → J → ℝ) (η ridge : ℝ) :
    step w η ridge (fun _ => 0) (fun _ => 0) = ((fun _ => 0),(fun _ => 0)) := by
  simp [step,push]

theorem decay_boundary_can_reach_zero (η ridge : ℝ) (boundary : η*ridge=1) :
    step (I := I) (J := J) (fun _ _ => 0) η ridge (fun _ => 1) (fun _ => 1) =
      ((fun _ => 0),(fun _ => 0)) := by
  simp [step,push,boundary]

end Dynamics

end KAM.PositiveRankOneLogistic
