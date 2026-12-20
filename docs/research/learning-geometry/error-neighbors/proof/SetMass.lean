import Table

noncomputable section
namespace SetMass
open Finset Gain

variable {V : Type} [Fintype V] [DecidableEq V]

/-- One prediction with a designated set of tokens and a realized token. -/
structure Row (V : Type) [Fintype V] where
  p : V → ℝ
  pos : ∀ i, 0 < p i
  normalized : ∑ i, p i = 1
  s : Finset V
  z : ℝ
  mass : ∑ i ∈ s, p i = prob z
  y : V

def side (r : Row V) (i : V) (u : ℝ) := if i ∈ r.s then prob u else 1 - prob u
def within (r : Row V) (i : V) := r.p i / side r i r.z
def edit (r : Row V) (d : ℝ) (i : V) := within r i * side r i (r.z+d)
def label (r : Row V) : ℝ := if r.y ∈ r.s then 1 else 0

theorem side_pos (r : Row V) (i : V) (u : ℝ) : 0 < side r i u := by
  unfold side
  split
  · exact (interior _).1
  · exact sub_pos.mpr (interior _).2

theorem within_pos (r : Row V) (i : V) : 0 < within r i :=
  div_pos (r.pos i) (side_pos r i _)

theorem edit_pos (r : Row V) (d : ℝ) (i : V) : 0 < edit r d i :=
  mul_pos (within_pos r i) (side_pos r i _)

theorem unchanged (r : Row V) (i : V) : edit r 0 i = r.p i := by
  simp only [edit, within, add_zero]
  exact div_mul_cancel₀ _ (side_pos r i _).ne'

theorem edited_mass (r : Row V) (d : ℝ) :
    ∑ i ∈ r.s, edit r d i = prob (r.z+d) := by
  calc
    _ = ∑ i ∈ r.s, r.p i / prob r.z * prob (r.z+d) := by
      apply sum_congr rfl
      intro i hi
      simp [edit, within, side, hi]
    _ = _ := by
      simp only [div_eq_mul_inv, ← sum_mul]
      rw [r.mass, mul_inv_cancel₀ (interior _).1.ne', one_mul]

theorem complement_mass (r : Row V) (d : ℝ) :
    ∑ i ∈ r.sᶜ, edit r d i = 1 - prob (r.z+d) := by
  have hc : ∑ i ∈ r.sᶜ, r.p i = 1 - prob r.z := by
    have h := sum_add_sum_compl r.s r.p
    rw [r.mass, r.normalized] at h
    linarith
  calc
    _ = ∑ i ∈ r.sᶜ, r.p i / (1 - prob r.z) * (1 - prob (r.z+d)) := by
      apply sum_congr rfl
      intro i hi
      simp [edit, within, side, mem_compl.mp hi]
    _ = _ := by
      simp only [div_eq_mul_inv, ← sum_mul]
      rw [hc, mul_inv_cancel₀ (sub_pos.mpr (interior _).2).ne', one_mul]

theorem normalized (r : Row V) (d : ℝ) : ∑ i, edit r d i = 1 := by
  rw [← sum_add_sum_compl r.s, edited_mass, complement_mass]
  ring

theorem conditional_preserved (r : Row V) (d : ℝ) (i : V) :
    edit r d i / side r i (r.z+d) = within r i := by
  exact mul_div_cancel_right₀ _ (side_pos r i _).ne'

theorem conditional_nll (r : Row V) (d : ℝ) (i : V) :
    -Real.log (edit r d i / side r i (r.z+d)) = -Real.log (r.p i / side r i r.z) := by
  rw [conditional_preserved, within]

theorem unique (r : Row V) (d : ℝ) (a : V → ℝ)
    (h : ∀ i, a i / side r i (r.z+d) = within r i) : a = edit r d := by
  funext i
  exact (div_eq_iff (side_pos r i _).ne').mp (h i)

theorem split_nll (r : Row V) (d : ℝ) :
    -Real.log (edit r d r.y) =
      ce (label r) (prob (r.z+d)) - Real.log (within r r.y) := by
  rw [edit, Real.log_mul (within_pos r r.y).ne' (side_pos r r.y _).ne']
  by_cases h : r.y ∈ r.s <;> simp [ce, label, side, h] <;> ring

theorem token_saving (r : Row V) (d : ℝ) :
    -Real.log (r.p r.y) - -Real.log (edit r d r.y) =
    ce (label r) (prob r.z) - ce (label r) (prob (r.z+d)) := by
  have h := split_nll r 0
  rw [unchanged, add_zero] at h
  rw [h, split_nll]
  ring
#print axioms side_pos
#print axioms within_pos
#print axioms edit_pos
#print axioms unchanged
#print axioms edited_mass
#print axioms complement_mass
#print axioms normalized
#print axioms conditional_preserved
#print axioms conditional_nll
#print axioms unique
#print axioms split_nll
#print axioms token_saving
end SetMass
