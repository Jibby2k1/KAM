import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Two prefix orders crossed with two suffix orders, for one head. -/
namespace Edges
noncomputable section

def energy (x y : ℝ) := (x^2+y^2)/2
def e (a b c d : ℝ) := ((c-a)+(d-b))/2
def l (a b c d : ℝ) := ((b-a)+(d-c))/2
def interact (a b c d : ℝ) := (d-c-b+a)/2

theorem common_interaction (a b c d : ℝ) :
    energy (c-a) (d-b) = (e a b c d)^2 + (interact a b c d)^2 ∧
    energy (b-a) (d-c) = (l a b c d)^2 + (interact a b c d)^2 := by
  unfold energy e l interact
  constructor <;> ring

theorem polarization (a b c d : ℝ) :
    energy (c-a) (d-b) - energy (b-a) (d-c) = (c-b)*(d-a) := by
  rw [(common_interaction a b c d).1, (common_interaction a b c d).2]
  unfold e l
  ring

theorem alignment (a b c d h : ℝ) :
    e a b c d * h = ((c-b)+(d-a))*h/2 := by
  unfold e
  ring

theorem pure_interaction (t r : ℝ) :
    let a := t+r
    let b := t-r
    let c := t-r
    let d := t+r
    e a b c d = 0 ∧ l a b c d = 0 ∧ interact a b c d = 2*r ∧
    energy (c-a) (d-b) = 4*r^2 ∧ energy (b-a) (d-c) = 4*r^2 := by
  dsimp only [energy, e, l, interact]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> ring

variable {I : Type*} [Fintype I]

def count (I : Type*) [Fintype I] : ℝ := Fintype.card I
def off (x y : I → ℝ) :=
  ((∑ i, x i)*(∑ i, y i) - ∑ i, x i*y i)/(count I*(count I-1))
def edgeU (x y : I → ℝ) := (off x x + off y y)/2

theorem diagonal_removal [DecidableEq I] (x y : I → ℝ) (hn : 1 < count I) :
    off x y * (count I*(count I-1)) =
      ∑ i, ∑ j ∈ Finset.univ.erase i, x i * y j := by
  have h : 0 < count I*(count I-1) := mul_pos (by linarith) (by linarith)
  unfold off
  rw [div_mul_cancel₀ _ h.ne', Finset.sum_mul, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.mul_sum, sub_eq_iff_eq_add]
  exact (Finset.sum_erase_add Finset.univ (fun j => x i * y j) (Finset.mem_univ i)).symm

theorem plugin (x : I → ℝ) (hn : 1 < count I) :
    off x x =
      (count I*((∑ i, x i)/count I)^2 - (∑ i, (x i)^2)/count I)/(count I-1) := by
  have hp : 0 < count I := by linarith
  have hm : 0 < count I - 1 := by linarith
  unfold off
  simp only [sq]
  field_simp

theorem symmetric (x y : I → ℝ) : off x y = off y x := by
  unfold off
  simp only [mul_comm]

theorem edge_decomposition (x y : I → ℝ) :
    edgeU x y = off (fun i => (x i+y i)/2) (fun i => (x i+y i)/2) +
      off (fun i => (y i-x i)/2) (fun i => (y i-x i)/2) := by
  have hd : (∑ i, ((x i+y i)/2)*((x i+y i)/2)) +
      (∑ i, ((y i-x i)/2)*((y i-x i)/2)) =
      ((∑ i, x i*x i) + (∑ i, y i*y i))/2 := by
    simp only [← Finset.sum_add_distrib, div_eq_mul_inv, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    ring
  unfold edgeU off
  conv_rhs => rw [← add_div, sub_add_sub_comm, hd]
  simp only [div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  ring

theorem crossed_u (a b c d : I → ℝ) :
    edgeU (c-a) (d-b) - edgeU (b-a) (d-c) = off (c-b) (d-a) := by
  have hd : ((∑ i, (c i-a i)*(c i-a i)) + (∑ i, (d i-b i)*(d i-b i))) -
      ((∑ i, (b i-a i)*(b i-a i)) + (∑ i, (d i-c i)*(d i-c i))) =
      2 * ∑ i, (c i-b i)*(d i-a i) := by
    simp only [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  unfold edgeU off
  simp only [Pi.sub_apply, ← add_div, ← sub_div]
  rw [sub_add_sub_comm, sub_add_sub_comm, sub_sub_sub_comm, hd]
  simp only [Finset.sum_sub_distrib]
  ring

theorem crossed_removal [DecidableEq I] (a b c d : I → ℝ) (hn : 1 < count I) :
    edgeU (c-a) (d-b) - edgeU (b-a) (d-c) =
      (∑ i, ∑ j ∈ Finset.univ.erase i, (c i-b i)*(d j-a j))/(count I*(count I-1)) := by
  have h : 0 < count I*(count I-1) := mul_pos (by linarith) (by linarith)
  rw [crossed_u, eq_div_iff h.ne']
  exact diagonal_removal (c-b) (d-a) hn

theorem two_report_example :
    let x : Bool → ℝ := fun i => if i then 1 else -1
    (∑ i, x i) = 0 ∧ off x x = -1 := by
  norm_num [off, count]

theorem all_pairs (x y : I → ℝ) :
    (∑ i, ∑ j, x i*y j)/(count I)^2 = ((∑ i, x i)/count I)*((∑ i, y i)/count I) := by
  simp only [← Finset.mul_sum, ← Finset.sum_mul, div_eq_mul_inv]
  ring

end
end Edges
#print axioms Edges.common_interaction
#print axioms Edges.polarization
#print axioms Edges.alignment
#print axioms Edges.pure_interaction
#print axioms Edges.diagonal_removal
#print axioms Edges.plugin
#print axioms Edges.symmetric
#print axioms Edges.edge_decomposition
#print axioms Edges.crossed_u
#print axioms Edges.crossed_removal
#print axioms Edges.two_report_example
#print axioms Edges.all_pairs
