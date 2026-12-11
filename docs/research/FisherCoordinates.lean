import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Consider the change of coordinates θ = U z. Score vectors and gradients in
the new coordinates are Uᵀ times their original values. A step in z maps back
by U. All results use exact real arithmetic and finite-dimensional vectors.
-/
namespace FisherCoordinates
open Matrix
noncomputable section

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- Second moment of the score vectors. The application to a finite model
uses the model probabilities as weights and centered log-probability scores. -/
def fisher (w : κ → ℝ) (s : κ → ι → ℝ) : Matrix ι ι ℝ :=
  ∑ k, w k • vecMulVec (s k) (s k)

/-- Transforming the individual score vectors gives the congruence transform
of the whole Fisher matrix, including its off-diagonal entries. -/
theorem fisher_transform (U : Matrix ι ι ℝ) (w : κ → ℝ) (s : κ → ι → ℝ) :
    fisher w (fun k => Uᵀ *ᵥ s k) = Uᵀ * fisher w s * U := by
  unfold fisher
  simp only [Finset.mul_sum, Finset.sum_mul, mul_smul_comm, smul_mul_assoc,
    mul_vecMulVec, vecMulVec_mul, mulVec_transpose]

/-- Fisher energy equals a weighted second moment of directional scores. -/
theorem score_energy (w : κ → ℝ) (s : κ → ι → ℝ) (d : ι → ℝ) :
    d ⬝ᵥ (fisher w s *ᵥ d) = ∑ k, w k * (s k ⬝ᵥ d)^2 := by
  classical
  have outer (v : ι → ℝ) : vecMulVec v v *ᵥ d = (v ⬝ᵥ d) • v := by
    funext i
    simp only [mulVec, dotProduct, vecMulVec_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro j _
    ring
  unfold fisher
  generalize (Finset.univ : Finset κ) = S
  induction S using Finset.induction_on with
  | empty => simp
  | @insert k S hk ih =>
    rw [Finset.sum_insert hk, Finset.sum_insert hk, add_mulVec, dotProduct_add, ih,
      smul_mulVec, dotProduct_smul, smul_eq_mul, outer, dotProduct_smul, smul_eq_mul,
      dotProduct_comm d (s k), sq]

/-- Trace, written as the sum of diagonal entries. -/
def tr (F : Matrix ι ι ℝ) : ℝ := ∑ i, F i i

theorem trace_cyclic (A B : Matrix ι ι ℝ) : tr (A * B) = tr (B * A) := by
  unfold tr
  simp only [Matrix.mul_apply]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  exact mul_comm _ _

variable [DecidableEq ι] {U : Matrix ι ι ℝ}

/-- Reconstructing an original vector from its rotated coordinates. -/
theorem recover (h : U * Uᵀ = 1) (d : ι → ℝ) : U *ᵥ (Uᵀ *ᵥ d) = d := by
  rw [mulVec_mulVec, h, one_mulVec]

theorem score_invariant (h : U * Uᵀ = 1) (x d : ι → ℝ) :
    (Uᵀ *ᵥ x) ⬝ᵥ (Uᵀ *ᵥ d) = x ⬝ᵥ d := by
  rw [dotProduct_mulVec, vecMul_transpose, recover h]

theorem trace_invariant (h : U * Uᵀ = 1) (F : Matrix ι ι ℝ) :
    tr (Uᵀ * F * U) = tr F := by
  rw [trace_cyclic, ← Matrix.mul_assoc, h, Matrix.one_mul]

/-- A scalar damping rule that depends on trace, including trace divided
by dimension times a fixed constant, gives the same value in either basis. -/
theorem damping_invariant (h : U * Uᵀ = 1) (F : Matrix ι ι ℝ) (rule : ℝ → ℝ) :
    rule (tr (Uᵀ * F * U)) = rule (tr F) := by
  rw [trace_invariant h]

theorem damped_congruence (h : Uᵀ * U = 1) (F : Matrix ι ι ℝ) (t : ℝ) :
    Uᵀ * (F + t • (1 : Matrix ι ι ℝ)) * U = Uᵀ * F * U + t • (1 : Matrix ι ι ℝ) := by
  rw [Matrix.mul_add, Matrix.add_mul, mul_smul_comm, Matrix.mul_one, smul_mul_assoc, h]

/-- Orthogonal changes of basis transport every full damped solution. -/
theorem solve_rotated (hL : Uᵀ * U = 1) (hR : U * Uᵀ = 1)
    (F : Matrix ι ι ℝ) (t : ℝ) (d g : ι → ℝ)
    (sol : (F + t • (1 : Matrix ι ι ℝ)) *ᵥ d = g) :
    (Uᵀ * F * U + t • (1 : Matrix ι ι ℝ)) *ᵥ (Uᵀ *ᵥ d) = Uᵀ *ᵥ g := by
  rw [← damped_congruence hL, ← mulVec_mulVec, recover hR, ← mulVec_mulVec, sol]

/-- Every exact rotated solution maps back to an original solution,
without a uniqueness assumption. -/
theorem solve_back (hL : Uᵀ * U = 1) (hR : U * Uᵀ = 1)
    (F : Matrix ι ι ℝ) (t : ℝ) (v g : ι → ℝ)
    (sol : (Uᵀ * F * U + t • (1 : Matrix ι ι ℝ)) *ᵥ v = Uᵀ *ᵥ g) :
    (F + t • (1 : Matrix ι ι ℝ)) *ᵥ (U *ᵥ v) = g := by
  rw [← damped_congruence hL, ← mulVec_mulVec, ← mulVec_mulVec] at sol
  have applied := congrArg U.mulVec sol
  rw [recover hR, recover hR] at applied
  exact applied

/-- With nonnegative weights and positive damping, any two solutions agree. -/
theorem damped_unique (w : κ → ℝ) (s : κ → ι → ℝ) (hw : ∀ k, 0 ≤ w k)
    (t : ℝ) (ht : 0 < t) (a b : ι → ℝ)
    (eq : (fisher w s + t • (1 : Matrix ι ι ℝ)) *ᵥ a =
      (fisher w s + t • (1 : Matrix ι ι ℝ)) *ᵥ b) : a = b := by
  by_contra h
  let d := a - b
  have hn : d ≠ 0 := sub_ne_zero.mpr h
  obtain ⟨i, hi⟩ := Function.ne_iff.mp hn
  have positive : 0 < d ⬝ᵥ d := by
    apply Finset.sum_pos' (fun j _ => mul_self_nonneg (d j))
    exact ⟨i, Finset.mem_univ i, mul_self_pos.mpr hi⟩
  have zero : (fisher w s + t • (1 : Matrix ι ι ℝ)) *ᵥ d = 0 := by
    unfold d
    rw [mulVec_sub, eq, sub_self]
  have hz := congrArg (fun v => d ⬝ᵥ v) zero
  dsimp only at hz
  rw [add_mulVec, smul_mulVec, one_mulVec, dotProduct_add, dotProduct_smul,
    smul_eq_mul, score_energy, dotProduct_zero] at hz
  exact (ne_of_gt (add_pos_of_nonneg_of_pos
    (Finset.sum_nonneg (fun k _ => mul_nonneg (hw k) (sq_nonneg (s k ⬝ᵥ d))))
    (mul_pos ht positive))) hz

/-- A separately computed exact solution in the new coordinates therefore
recovers the same original direction under positive damping. -/
theorem mapped_solution (hL : Uᵀ * U = 1) (hR : U * Uᵀ = 1)
    (w : κ → ℝ) (s : κ → ι → ℝ) (hw : ∀ k, 0 ≤ w k)
    (t : ℝ) (ht : 0 < t) (d g v : ι → ℝ)
    (sol : (fisher w s + t • (1 : Matrix ι ι ℝ)) *ᵥ d = g)
    (rot : (fisher w (fun k => Uᵀ *ᵥ s k) + t • (1 : Matrix ι ι ℝ)) *ᵥ v = Uᵀ *ᵥ g) :
    U *ᵥ v = d := by
  rw [fisher_transform] at rot
  exact damped_unique w s hw t ht _ _ ((solve_back hL hR _ _ _ _ rot).trans sol.symm)

theorem quadratic_invariant (h : U * Uᵀ = 1) (F : Matrix ι ι ℝ) (d : ι → ℝ) :
    (Uᵀ *ᵥ d) ⬝ᵥ ((Uᵀ * F * U) *ᵥ (Uᵀ *ᵥ d)) = d ⬝ᵥ (F *ᵥ d) := by
  rw [← mulVec_mulVec, recover h, ← mulVec_mulVec, score_invariant h]

/-- Replacing F by its diagonal before solving. -/
def diagonalStep (F : Matrix ι ι ℝ) (t : ℝ) (g : ι → ℝ) : ι → ℝ :=
  fun i => g i / (F i i + t)

theorem diagonal_solve (F : Matrix ι ι ℝ) (t : ℝ) (g : ι → ℝ)
    (h : ∀ i, F i i + t ≠ 0) :
    (diagonal (diag F) + t • (1 : Matrix ι ι ℝ)) *ᵥ diagonalStep F t g = g := by
  rw [add_mulVec, smul_mulVec, one_mulVec]
  funext i
  rw [Pi.add_apply, mulVec_diagonal, Pi.smul_apply, smul_eq_mul, diag_apply, ← add_mul]
  exact mul_div_cancel₀ _ (h i)

namespace Example

def weights : Fin 3 → ℝ := ![1/4, 1/4, 1/2]
def scores : Fin 3 → Fin 2 → ℝ := ![![1,2], ![1,-2], ![-1,0]]
def F : Matrix (Fin 2) (Fin 2) ℝ := !![1,0; 0,2]
def g : Fin 2 → ℝ := ![1,0]
def rotation : Matrix (Fin 2) (Fin 2) ℝ := !![3/5,-4/5; 4/5,3/5]

/-- The example is a normalized, centered, finite score distribution.
Its negative score on the third outcome is the chosen gradient. -/
theorem score_model :
    (∀ k, 0 < weights k) ∧ (∑ k, weights k) = 1 ∧
    (∑ k, weights k • scores k) = 0 ∧ fisher weights scores = F ∧ -scores 2 = g := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro k
    fin_cases k <;> norm_num [weights]
  · norm_num [weights, Fin.sum_univ_succ]
  · funext i
    fin_cases i <;> norm_num [weights, scores, Fin.sum_univ_succ]
  · ext i j
    fin_cases i <;> fin_cases j <;>
      norm_num [F, fisher, weights, scores, Fin.sum_univ_succ, vecMulVec_apply]
  · funext i
    change -(![-1,0] : Fin 2 → ℝ) i = (![1,0] : Fin 2 → ℝ) i
    fin_cases i <;> norm_num

theorem orthogonal : rotationᵀ * rotation = 1 ∧ rotation * rotationᵀ = 1 := by
  constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    norm_num [rotation, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply]

theorem rotated_matrix :
    rotationᵀ * F * rotation = !![41/25,12/25; 12/25,34/25] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [rotation, F, Matrix.mul_apply, Fin.sum_univ_two]

def mapped (t : ℝ) : Fin 2 → ℝ :=
  rotation *ᵥ diagonalStep (rotationᵀ * F * rotation) t (rotationᵀ *ᵥ g)

theorem diagonal_denominators (t : ℝ) (ht : 0 ≤ t) :
    (∀ i, F i i + t ≠ 0) ∧ (∀ i, (rotationᵀ * F * rotation) i i + t ≠ 0) := by
  rw [rotated_matrix]
  constructor <;> intro i <;> fin_cases i <;> norm_num [F] <;> linarith

theorem original_full_step (t : ℝ) (ht : 0 ≤ t) :
    (F + t • (1 : Matrix (Fin 2) (Fin 2) ℝ)) *ᵥ diagonalStep F t g = g := by
  have hd : diagonal (diag F) = F := by
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [diagonal, F]
  have h := diagonal_solve F t g (diagonal_denominators t ht).1
  rw [hd] at h
  exact h

theorem second_coordinate (t : ℝ) (ht : 0 ≤ t) :
    mapped t 1 = -84 / ((25*t+41)*(25*t+34)) := by
  unfold mapped
  rw [rotated_matrix]
  norm_num [rotation, diagonalStep, g, mulVec, dotProduct, Fin.sum_univ_two]
  field_simp
  ring

theorem original_positive (t : ℝ) (ht : 0 ≤ t) : 0 < diagonalStep F t g 0 := by
  norm_num [diagonalStep, F, g]
  linarith

/-- No positive step rescaling in the rotated coordinates can recover
even an arbitrary real multiple of the original diagonal direction. -/
theorem diagonal_not_collinear (t : ℝ) (ht : 0 ≤ t) (a b : ℝ) (hb : 0 < b) :
    a • diagonalStep F t g ≠ b • mapped t := by
  intro he
  have eq := congrFun he 1
  rw [Pi.smul_apply, Pi.smul_apply, second_coordinate t ht, smul_eq_mul, smul_eq_mul] at eq
  have zero : diagonalStep F t g 1 = 0 := by simp [diagonalStep, g]
  rw [zero, mul_zero] at eq
  have neg : b * (-84 / ((25*t+41)*(25*t+34))) < 0 :=
    mul_neg_of_pos_of_neg hb (div_neg_of_neg_of_pos (by norm_num) (by positivity))
  exact (ne_of_lt neg) eq.symm

end Example

#print axioms fisher_transform
#print axioms score_energy
#print axioms trace_cyclic
#print axioms recover
#print axioms score_invariant
#print axioms trace_invariant
#print axioms damping_invariant
#print axioms damped_congruence
#print axioms solve_rotated
#print axioms solve_back
#print axioms damped_unique
#print axioms mapped_solution
#print axioms quadratic_invariant
#print axioms diagonal_solve
#print axioms Example.score_model
#print axioms Example.orthogonal
#print axioms Example.rotated_matrix
#print axioms Example.diagonal_denominators
#print axioms Example.original_full_step
#print axioms Example.second_coordinate
#print axioms Example.original_positive
#print axioms Example.diagonal_not_collinear

end
end FisherCoordinates
