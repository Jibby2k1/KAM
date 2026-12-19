import Bound
noncomputable section
namespace Conditional
open Real Finset Bound
variable {I E J : Type} [Fintype I] [Fintype E] [Fintype J]

/-- One conditional distribution, with the visible input and memory fixed. -/
structure Law (I : Type) [Fintype I] where
  q : I → ℝ
  nonneg : ∀ i, 0 ≤ q i
  mass : ∑ i, q i = 1

def avg (Q : Law I) (f : I → ℝ) := ∑ y, Q.q y * f y
def projected (Q : Law I) (p x : I → ℝ) := ∑ i, (Q.q i - p i) * x i
def predictable (Q : Law I) (p : I → ℝ) (A : E → I → ℝ) :=
  ∑ e, |projected Q p (A e)|
def oracle (Q : Law I) (p : I → ℝ) (A : E → I → ℝ) (e : E) :=
  choose (projected Q p (A e))

theorem mean_alignment (Q : Law I) (p x : I → ℝ) :
    avg Q (fun y => align y p x) = projected Q p x := by
  simp only [avg, align, projected, mul_sub, sub_mul, sum_sub_distrib,
    ← sum_mul, Q.mass, one_mul]

theorem edit_projected (Q : Law I) (p : I → ℝ) (A : E → I → ℝ) (g : E → ℝ) :
    projected Q p (edit A g) = ∑ e, g e * projected Q p (A e) := by
  simp only [projected, edit, mul_sum]
  rw [sum_comm (s := (univ : Finset I)) (t := (univ : Finset E))]
  apply sum_congr rfl
  intro e _
  apply sum_congr rfl
  intro i _
  ring

theorem projected_bound (Q : Law I) (p : I → ℝ) (A : E → I → ℝ)
    {g : E → ℝ} (h : allowed g) :
    projected Q p (edit A g) ≤ predictable Q p A := by
  rw [edit_projected]
  apply sum_le_sum
  intro e _
  refine (le_abs_self _).trans ?_
  rw [abs_mul]
  exact (mul_le_mul_of_nonneg_right (h e) (abs_nonneg _)).trans (le_of_eq (one_mul _))

omit [Fintype E] in
theorem oracle_allowed (Q : Law I) (p : I → ℝ) (A : E → I → ℝ) :
    allowed (oracle Q p A) := fun _ => choose_bound _

theorem oracle_attains (Q : Law I) (p : I → ℝ) (A : E → I → ℝ) :
    avg Q (fun y => align y p (edit A (oracle Q p A))) = predictable Q p A := by
  simp only [mean_alignment, edit_projected, oracle, choose_exact, predictable]

theorem assignment_bound (Q : Law I) (p : I → ℝ) (A : E → I → ℝ)
    (W : Weights E J) {r : E → J → ℝ} (h : probabilities r) :
    avg Q (fun y => align y p (assignment A W r)) ≤ predictable Q p A := by
  rw [assignment_edit, mean_alignment]
  exact projected_bound Q p A (effective_allowed W h)

theorem assignment_maximum (Q : Law I) (p : I → ℝ) (A : E → I → ℝ)
    (W : Weights E J) :
    ∃ r : E → J → ℝ, probabilities r ∧
    avg Q (fun y => align y p (assignment A W r)) = predictable Q p A := by
  obtain ⟨r,hr,he⟩ := realize W (oracle_allowed Q p A)
  refine ⟨r, hr, ?_⟩
  rw [assignment_edit, he]
  exact oracle_attains Q p A

theorem zero_iff_orthogonal (Q : Law I) (p : I → ℝ) (A : E → I → ℝ) :
    predictable Q p A = 0 ↔ ∀ e, projected Q p (A e) = 0 := by
  rw [predictable, sum_eq_zero_iff_of_nonneg (fun _ _ => abs_nonneg _)]
  simp

theorem calibration (Q : Law I) (A : E → I → ℝ) : predictable Q Q.q A = 0 := by
  rw [zero_iff_orthogonal]
  simp [projected]

#print axioms mean_alignment
#print axioms edit_projected
#print axioms projected_bound
#print axioms oracle_allowed
#print axioms oracle_attains
#print axioms assignment_bound
#print axioms assignment_maximum
#print axioms zero_iff_orthogonal
#print axioms calibration

end Conditional
