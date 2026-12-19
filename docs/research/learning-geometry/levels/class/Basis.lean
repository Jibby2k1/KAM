import Outcome
import Witness
noncomputable section
namespace Paired
open Finset Real

variable {V H : Type} [AddCommGroup V] [Module ℝ V] [Fintype H]

def zeroReader (V H : Type) [AddCommGroup V] [Module ℝ V] : Reader V H where
  W _ := 0
  a _ := 0
  b _ := 0

theorem zero_margin (h u : ℝ → V) :
    paired (score id (zeroReader V H)) h u = fun _ _ => 0 := by
  funext a s
  simp [paired, score, unit, zeroReader]

theorem floors_attained (V H : Type) [AddCommGroup V] [Module ℝ V] [Fintype H]
    (h u : ℝ → V) (b T : ℝ) :
    balanced b (paired (score id (zeroReader V H)) h u) keyLoss = log 2 ∧
    balanced b (paired (score id (zeroReader V H)) h u) (outputLoss T) = log 2 := by
  rw [zero_margin]
  exact ⟨logistic_attained b, output_attained T b⟩

/-- A common linear map preserves cancellation. It need not be invertible. -/
theorem after_map (m : Reader V H) (M : V →ₗ[ℝ] V) (h u : ℝ → V) :
    blind (paired (fun x => score id m (M x)) h u) := by
  have eq : paired (fun x => score id m (M x)) h u =
      paired (score id m) (fun a => M (h a)) (fun s => M (u s)) := by
    funext a s
    simp [paired]
  rw [eq]
  exact linear_blind m _ _

/-- With an inverse available in the function class, change each hidden form. -/
def rebase (M : V ≃ₗ[ℝ] V) (m : Reader V H) : Reader V H where
  W i := (m.W i).comp M.symm.toLinearMap
  a := m.a
  b := m.b

theorem recovered (M : V ≃ₗ[ℝ] V) (m : Reader V H) (f : ℝ → ℝ) (x : V) :
    score f (rebase M m) (M x) = score f m x := by
  simp [score, rebase]

theorem rotated_witness (M : V ≃ₗ[ℝ] V) (A B : V →ₗ[ℝ] ℝ) (x y : V)
    (ha : sign (A x)) (hb : sign (B x)) (hA : A y = A x) (hB : B y = -(B x)) :
    credit (A x * B x) (score abs (rebase M (witness A B)) (M x) -
      score abs (rebase M (witness A B)) (M y)) = 1 := by
  rw [recovered, recovered]
  exact correct_key A B x y ha hb hA hB

#print axioms zero_margin
#print axioms floors_attained
#print axioms after_map
#print axioms recovered
#print axioms rotated_witness

end Paired
