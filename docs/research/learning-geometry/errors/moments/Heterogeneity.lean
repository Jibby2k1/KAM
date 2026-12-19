import Design

noncomputable section
namespace Moments
open Finset
variable {X F : Type} [Fintype X] [Fintype F]

def between (P Q : Law X) (g : X → X → ℝ) :=
  ∑ x, ∑ y, P.p x * Q.p y * g x y

theorem between_dot (P Q : Law X) (r : X → ℝ) (φ : X → F → ℝ) :
    between P Q (score r φ) = ∑ f, moment P.p r φ f * moment Q.p r φ f := by
  conv_rhs => arg 2; ext; rw [mul_comm]
  simp only [between, score, kernel, moment, sum_mul, mul_sum]
  rw [sum_comm (s := (univ : Finset F)) (t := (univ : Finset X))]
  apply sum_congr rfl
  intro i _
  rw [sum_comm (s := (univ : Finset F)) (t := (univ : Finset X))]
  apply sum_congr rfl
  intro j _
  apply sum_congr rfl
  intro f _
  ring

theorem between_distance (P Q : Law X) (r : X → ℝ) (φ : X → F → ℝ) :
    2 * between P Q (score r φ) =
      independent P (score r φ) + independent Q (score r φ) -
      ∑ f, (moment P.p r φ f - moment Q.p r φ f) ^ 2 := by
  rw [between_dot, fresh_pair, fresh_pair, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intro f _
  ring

/-- The difference-of-sources condition can itself change the population target. -/
theorem conditioned_negative :
    let P : Law Bool := ⟨fun _ => 1 / 2, fun _ => by norm_num, by norm_num [Fintype.sum_bool]⟩
    let r := fun b : Bool => if b then (1 / 2 : ℝ) else -(1 / 2 : ℝ)
    let φ := fun (_ : Bool) (_ : Unit) => (1 : ℝ)
    independent P (score r φ) = 0 ∧
    independent P (fun x y => if x = y then 0 else (1 : ℝ)) = 1 / 2 ∧
    independent P (fun x y => if x = y then 0 else score r φ x y) /
      independent P (fun x y => if x = y then 0 else (1 : ℝ)) = -(1 / 4 : ℝ) := by
  norm_num [independent, kernel, score, Fintype.sum_bool, Fintype.sum_unique]

#print axioms between_dot
#print axioms between_distance
#print axioms conditioned_negative

end Moments
