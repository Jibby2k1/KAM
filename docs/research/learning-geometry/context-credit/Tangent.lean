import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace ScalarEdit
noncomputable section
def line (g : ℝ → ℝ) (a u t : ℝ) := g a + u * (t - a)
def supports (g : ℝ → ℝ) (a u : ℝ) := ∀ t : ℝ, 0 ≤ t → g t ≤ line g a u t
def cross (g : ℝ → ℝ) (a b u v : ℝ) := a + (line g b v a - g a) / (u - v)
variable {g : ℝ → ℝ} {a b u v t R L : ℝ}

theorem zeroOptimal (h : supports g 0 u) (hu : u ≤ 0) (ht : 0 ≤ t) :
    g t ≤ g 0 := by
  apply (h t ht).trans
  unfold line
  exact add_le_of_nonpos_right (mul_nonpos_of_nonpos_of_nonneg hu (sub_nonneg.mpr ht))

theorem crossEq (hu : 0 < u) (hv : v ≤ 0) :
    line g a u (cross g a b u v) = line g b v (cross g a b u v) := by
  have hd : u - v ≠ 0 := ne_of_gt (by linarith)
  unfold cross line
  field_simp
  ring

theorem crossBounds (ha : 0 ≤ a) (hb : 0 ≤ b) (hu : 0 < u) (hv : v ≤ 0)
    (h : supports g a u) (k : supports g b v) :
    a ≤ cross g a b u v ∧ cross g a b u v ≤ b := by
  have hd : 0 < u - v := by linarith
  constructor
  · exact le_add_of_nonneg_right (div_nonneg (sub_nonneg.mpr (k a ha)) hd.le)
  · unfold cross
    rw [add_comm, ← le_sub_iff_add_le, div_le_iff₀ hd]
    have hh := h b hb
    unfold line at *
    linarith

theorem globalUpper (hu : 0 < u) (hv : v ≤ 0) (h : supports g a u)
    (k : supports g b v) (ht : 0 ≤ t) :
    g t ≤ line g a u (cross g a b u v) := by
  rcases le_total t (cross g a b u v) with hl | hr
  · exact (h t ht).trans (add_le_add_left (mul_le_mul_of_nonneg_left
      (sub_le_sub_right hl a) hu.le) _)
  · rw [crossEq hu hv]
    exact (k t ht).trans (add_le_add_left (mul_le_mul_of_nonpos_left
      (sub_le_sub_right hr b) hv) _)

theorem rejectScalar (hz : g 0 = 0) (h : supports g 0 u) (k : supports g (1/2) v)
    (hR : 0 < R) (hu : 0 < R - u / 2) (hv : 0 < -v)
    (hmid : 0 < R - g (1/2)) (ht : 0 ≤ t) : g t < R := by
  rcases le_total t (1/2) with hl | hr
  · apply lt_of_le_of_lt (h t ht)
    unfold line
    rw [hz, zero_add, sub_zero]
    rcases le_total u 0 with hn | hp
    · exact lt_of_le_of_lt (mul_nonpos_of_nonpos_of_nonneg hn ht) hR
    · linarith [mul_le_mul_of_nonneg_left hl hp]
  · apply lt_of_le_of_lt (k t ht)
    unfold line
    have hn : v ≤ 0 := by linarith
    linarith [mul_nonpos_of_nonpos_of_nonneg hn (sub_nonneg.mpr hr)]

theorem rejectBoth (hz : g 0 = 0) (h : supports g 0 u) (k : supports g (1/2) v)
    (hR : 0 < R) (hu : 0 < R - u / 2) (hv : 0 < -v)
    (hmid : 0 < R - g (1/2)) (hL : 0 < R - L) :
    (∀ s : ℝ, 0 ≤ s → g s < R) ∧ L < R :=
  ⟨fun _ ht => rejectScalar hz h k hR hu hv hmid ht, sub_pos.mp hL⟩
end
end ScalarEdit
#print axioms ScalarEdit.zeroOptimal
#print axioms ScalarEdit.crossEq
#print axioms ScalarEdit.crossBounds
#print axioms ScalarEdit.globalUpper
#print axioms ScalarEdit.rejectScalar
#print axioms ScalarEdit.rejectBoth
