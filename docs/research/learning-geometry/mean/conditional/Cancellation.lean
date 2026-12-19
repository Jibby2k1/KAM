import Oracle
noncomputable section
namespace Conditional
open Real Finset Bound
variable {I E : Type} [Fintype I] [Fintype E]

def positive (Q : Law I) (f : I → ℝ) := avg Q (fun y => max (f y) 0)
def negative (Q : Law I) (f : I → ℝ) := avg Q (fun y => max (-f y) 0)
def cancel (Q : Law I) (f : I → ℝ) := min (positive Q f) (negative Q f)
def score (p x : I → ℝ) (y : I) := align y p x
def hindsight (Q : Law I) (p : I → ℝ) (A : E → I → ℝ) :=
  avg Q (fun y => support y p A)

theorem pos_nonneg (Q : Law I) (f : I → ℝ) : 0 ≤ positive Q f :=
  sum_nonneg (fun y _ => mul_nonneg (Q.nonneg y) (le_max_right _ _))

theorem neg_nonneg (Q : Law I) (f : I → ℝ) : 0 ≤ negative Q f :=
  sum_nonneg (fun y _ => mul_nonneg (Q.nonneg y) (le_max_right _ _))

theorem cancel_nonneg (Q : Law I) (f : I → ℝ) : 0 ≤ cancel Q f :=
  le_min (pos_nonneg Q f) (neg_nonneg Q f)

theorem mean_split (Q : Law I) (f : I → ℝ) :
    avg Q f = positive Q f - negative Q f := by
  unfold positive negative avg
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro y _
  dsimp only
  rcases le_total (f y) 0 with h|h
  · rw [max_eq_right h, max_eq_left (neg_nonneg_of_nonpos h)]
    ring
  · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
    ring

theorem absolute_split (Q : Law I) (f : I → ℝ) :
    avg Q (fun y => |f y|) = positive Q f + negative Q f := by
  unfold positive negative avg
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro y _
  dsimp only
  rcases le_total (f y) 0 with h|h
  · rw [max_eq_right h, max_eq_left (neg_nonneg_of_nonpos h), abs_of_nonpos h]
    ring
  · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h), abs_of_nonneg h]
    ring

theorem cancellation (Q : Law I) (f : I → ℝ) :
    avg Q (fun y => |f y|) - |avg Q f| = 2 * cancel Q f := by
  rw [absolute_split, mean_split Q f, cancel]
  rcases le_total (positive Q f) (negative Q f) with h|h
  · rw [min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
    ring

theorem gap (Q : Law I) (p : I → ℝ) (A : E → I → ℝ) :
    hindsight Q p A - predictable Q p A = 2 * ∑ e, cancel Q (score p (A e)) := by
  simp only [hindsight, support, avg, mul_sum, predictable]
  rw [sum_comm (s := (univ : Finset I)) (t := (univ : Finset E)),
    ← sum_sub_distrib]
  apply sum_congr rfl
  intro e _
  rw [← cancellation, ← mean_alignment]
  rfl

theorem hindsight_upper (Q : Law I) (p : I → ℝ) (A : E → I → ℝ) :
    predictable Q p A ≤ hindsight Q p A := by
  apply sub_nonneg.mp
  rw [gap]
  exact mul_nonneg (by norm_num) (sum_nonneg fun _ _ => cancel_nonneg _ _)

theorem zero_cancel (Q : Law I) (f : I → ℝ) :
    cancel Q f = 0 ↔ positive Q f = 0 ∨ negative Q f = 0 := by
  unfold cancel
  rcases le_total (positive Q f) (negative Q f) with h|h
  · rw [min_eq_left h]
    exact ⟨Or.inl, fun a => a.elim id (fun b => le_antisymm (h.trans_eq b) (pos_nonneg Q f))⟩
  · rw [min_eq_right h]
    exact ⟨Or.inr, fun a => a.elim (fun b => le_antisymm (h.trans_eq b) (neg_nonneg Q f)) id⟩

theorem no_conflict (Q : Law I) (p : I → ℝ) (A : E → I → ℝ) :
    hindsight Q p A = predictable Q p A ↔
    ∀ e, positive Q (score p (A e)) = 0 ∨ negative Q (score p (A e)) = 0 := by
  rw [← sub_eq_zero, gap, mul_eq_zero,
      sum_eq_zero_iff_of_nonneg (fun _ _ => cancel_nonneg _ _)]
  simp [zero_cancel]

#print axioms pos_nonneg
#print axioms neg_nonneg
#print axioms cancel_nonneg
#print axioms mean_split
#print axioms absolute_split
#print axioms cancellation
#print axioms gap
#print axioms hindsight_upper
#print axioms zero_cancel
#print axioms no_conflict

end Conditional
