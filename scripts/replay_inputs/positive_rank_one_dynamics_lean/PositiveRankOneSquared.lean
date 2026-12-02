import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

namespace KAM.PositiveRankOneSquared

open scoped BigOperators

variable {I J : Type*}

noncomputable def row (s : Finset J) (w y v : J → ℝ) (ridge t : ℝ) : ℝ :=
  (∑ j ∈ s, (w j / 2) * (t * v j - y j)^2) + (ridge/2)*t^2

def curvature (s : Finset J) (w v : J → ℝ) (ridge : ℝ) : ℝ :=
  ridge + ∑ j ∈ s, w j * (v j)^2

def force (s : Finset J) (w y v : J → ℝ) : ℝ := ∑ j ∈ s, w j * y j * v j

theorem exact_row_quadratic (s : Finset J) (w y v : J → ℝ) (ridge t : ℝ) :
    row s w y v ridge t = curvature s w v ridge / 2 * t^2 - force s w y v * t +
      ∑ j ∈ s, (w j/2)*(y j)^2 := by
  unfold row curvature force
  have per : (∑ j ∈ s, w j / 2 * (t * v j - y j) ^ 2) =
      ∑ j ∈ s, ((w j * v j ^ 2) * (t^2/2) - (w j * y j * v j) * t + (w j/2)*(y j)^2) := by
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [per]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul]
  ring

theorem row_derivative (s : Finset J) (w y v : J → ℝ) (ridge t : ℝ) :
    HasDerivAt (row s w y v ridge) (curvature s w v ridge * t - force s w y v) t := by
  let c := curvature s w v ridge
  let d := force s w y v
  let b := ∑ j ∈ s, (w j/2)*(y j)^2
  have hs : HasDerivAt (fun x => c/2*x^2) (c*t) t := by
    convert ((hasDerivAt_id' t).pow 2).const_mul (c/2) using 1
    ring
  have hl : HasDerivAt (fun x => d*x) d t := by simpa using (hasDerivAt_id' t).const_mul d
  have pointwise : row s w y v ridge = fun x => c/2*x^2-d*x+b := by
    funext x
    exact exact_row_quadratic s w y v ridge x
  rw [pointwise]
  have hdiff : HasDerivAt (fun x => c/2*x^2-d*x) (c*t-d) t := HasDerivAt.sub hs hl
  simpa only [c,d] using hdiff.add_const b

variable [Fintype I] [Fintype J]

noncomputable def objective (w y : I → J → ℝ) (ridge : ℝ) (u : I → ℝ) (v : J → ℝ) : ℝ :=
  (∑ i, row Finset.univ (w i) (y i) v ridge (u i)) + (ridge/2) * ∑ j, (v j)^2

theorem objective_transpose (w y : I → J → ℝ) (ridge : ℝ) (u : I → ℝ) (v : J → ℝ) :
    objective w y ridge u v = objective (fun j i => w i j) (fun j i => y i j) ridge v u := by
  simp only [objective, row, Finset.sum_add_distrib, ← Finset.mul_sum]
  have h : (∑ i, ∑ j, w i j/2*(u i*v j-y i j)^2) = ∑ j, ∑ i, w i j/2*(v j*u i-y i j)^2 := by
    rw [Finset.sum_comm]
    simp only [mul_comm (u _)]
  rw [h]
  ring

theorem objective_left_derivative [DecidableEq I]
    (w y : I → J → ℝ) (ridge : ℝ) (u : I → ℝ) (v : J → ℝ) (i : I) :
    HasDerivAt (fun t => objective w y ridge (Function.update u i t) v)
      (curvature Finset.univ (w i) v ridge * u i - force Finset.univ (w i) (y i) v) (u i) := by
  let c := (∑ l ∈ Finset.univ.erase i, row Finset.univ (w l) (y l) v ridge (u l)) +
    (ridge/2) * (∑ j, (v j)^2)
  have h (t : ℝ) : objective w y ridge (Function.update u i t) v = row Finset.univ (w i) (y i) v ridge t + c := by
    unfold objective
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i), Function.update_self]
    have ho : (∑ l ∈ Finset.univ.erase i, row Finset.univ (w l) (y l) v ridge (Function.update u i t l)) =
        ∑ l ∈ Finset.univ.erase i, row Finset.univ (w l) (y l) v ridge (u l) := by
      refine Finset.sum_congr rfl ?_
      intro j hj
      rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
    rw [ho]
    unfold c
    ring
  simpa only [h] using (row_derivative Finset.univ (w i) (y i) v ridge (u i)).add_const c

theorem objective_right_derivative [DecidableEq J]
    (w y : I → J → ℝ) (ridge : ℝ) (u : I → ℝ) (v : J → ℝ) (j : J) :
    HasDerivAt (fun t => objective w y ridge u (Function.update v j t))
      (curvature Finset.univ (fun i => w i j) u ridge * v j -
        force Finset.univ (fun i => w i j) (fun i => y i j) u) (v j) := by
  rw [show (fun t => objective w y ridge u (Function.update v j t)) =
      fun t => objective (fun j i => w i j) (fun j i => y i j) ridge (Function.update v j t) u from
    funext fun t => objective_transpose w y ridge u (Function.update v j t)]
  exact objective_left_derivative (fun j i => w i j) (fun j i => y i j) ridge v u j

def step (w y : I → J → ℝ) (η ridge : ℝ) (u : I → ℝ) (v : J → ℝ) : (I → ℝ) × (J → ℝ) :=
  (fun i => (1-η*curvature Finset.univ (w i) v ridge) * u i + η*force Finset.univ (w i) (y i) v,
   fun j => (1-η*curvature Finset.univ (fun i => w i j) u ridge) * v j +
     η*force Finset.univ (fun i => w i j) (fun i => y i j) u)

theorem step_is_simultaneous_gradient [DecidableEq I] [DecidableEq J]
    (w y : I → J → ℝ) (η ridge : ℝ) (u : I → ℝ) (v : J → ℝ) :
    step w y η ridge u v =
      (fun i => u i - η * deriv (fun t => objective w y ridge (Function.update u i t) v) (u i),
       fun j => v j - η * deriv (fun t => objective w y ridge u (Function.update v j t)) (v j)) := by
  apply Prod.ext
  · funext i
    simp only [step]
    rw [(objective_left_derivative w y ridge u v i).deriv]
    ring
  · funext j
    simp only [step]
    rw [(objective_right_derivative w y ridge u v j).deriv]
    ring

omit [Fintype J] in
theorem force_nonneg (s : Finset J) (w y v : J → ℝ)
    (w₀ : ∀ j ∈ s, 0 ≤ w j) (y₀ : ∀ j ∈ s, 0 ≤ y j) (v₀ : ∀ j ∈ s, 0 ≤ v j) :
    0 ≤ force s w y v := by
  apply Finset.sum_nonneg
  intro j hj
  exact mul_nonneg (mul_nonneg (w₀ j hj) (y₀ j hj)) (v₀ j hj)

theorem step_preserves_positive_factors (w y : I → J → ℝ) (η ridge : ℝ) (u : I → ℝ) (v : J → ℝ)
    (w₀ : ∀ i j, 0 ≤ w i j) (y₀ : ∀ i j, 0 ≤ y i j)
    (u₀ : ∀ i, 0 < u i) (v₀ : ∀ j, 0 < v j) (η₀ : 0 ≤ η)
    (rows : ∀ i, η*curvature Finset.univ (w i) v ridge < 1)
    (cols : ∀ j, η*curvature Finset.univ (fun i => w i j) u ridge < 1) :
    (∀ i, 0 < (step w y η ridge u v).1 i) ∧ (∀ j, 0 < (step w y η ridge u v).2 j) := by
  constructor
  · intro i
    exact add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr (rows i)) (u₀ i))
      (mul_nonneg η₀ (force_nonneg Finset.univ (w i) (y i) v
        (fun j _ => w₀ i j) (fun j _ => y₀ i j) (fun j _ => (v₀ j).le)))
  · intro j
    exact add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr (cols j)) (v₀ j))
      (mul_nonneg η₀ (force_nonneg Finset.univ (fun i => w i j) (fun i => y i j) u
        (fun i _ => w₀ i j) (fun i _ => y₀ i j) (fun i _ => (u₀ i).le)))

theorem zero_pair_stationary (w y : I → J → ℝ) (η ridge : ℝ) :
    step w y η ridge (fun _ => 0) (fun _ => 0) = ((fun _ => 0),(fun _ => 0)) := by
  simp [step, force]

theorem trajectory_preserves_positive_factors (w y : I → J → ℝ) (η : ℕ → ℝ) (ridge : ℝ)
    (u : ℕ → I → ℝ) (v : ℕ → J → ℝ)
    (w₀ : ∀ i j, 0 ≤ w i j) (y₀ : ∀ i j, 0 ≤ y i j)
    (u₀ : ∀ i, 0 < u 0 i) (v₀ : ∀ j, 0 < v 0 j) (η₀ : ∀ n, 0 ≤ η n)
    (law : ∀ n, (u (n+1),v (n+1)) = step w y (η n) ridge (u n) (v n))
    (rows : ∀ n i, η n * curvature Finset.univ (w i) (v n) ridge < 1)
    (cols : ∀ n j, η n * curvature Finset.univ (fun i => w i j) (u n) ridge < 1)
    (n : ℕ) : (∀ i, 0 < u n i) ∧ (∀ j, 0 < v n j) := by
  induction n with
  | zero => exact ⟨u₀,v₀⟩
  | succ n ih =>
    change (∀ i, 0 < (u (n+1), v (n+1)).1 i) ∧ (∀ j, 0 < (u (n+1), v (n+1)).2 j)
    rw [law n]
    exact step_preserves_positive_factors w y (η n) ridge (u n) (v n)
      w₀ y₀ ih.1 ih.2 (η₀ n) (rows n) (cols n)

theorem bounded_curvature_step (upper c : ℝ) (nonnegative : 0 ≤ upper) (bounded : c ≤ upper) :
    0 ≤ 1/(1+upper) ∧ (1/(1+upper))*c < 1 := by
  have pos : 0 < 1+upper := by linarith
  refine ⟨(div_pos zero_lt_one pos).le, ?_⟩
  rw [one_div, inv_mul_eq_div, div_lt_iff₀ pos]
  linarith

theorem no_ridge_above_curvature_bound_can_flip :
    let after := step (I := Fin 1) (J := Fin 1) (fun _ _ => 1) (fun _ _ => 1) 1 0 (fun _ => 1) (fun _ => 2)
    after.1 0 = -1 ∧ after.2 0 = 1 := by
  norm_num [step, curvature, force, Fin.sum_univ_one]

end KAM.PositiveRankOneSquared
