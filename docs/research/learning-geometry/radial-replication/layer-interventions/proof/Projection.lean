import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Module
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Single attention row. The segment keeps the earlier values' conditional mixture fixed. -/
namespace CausalRow
noncomputable section

def mass (w c : ℝ) := w + c * (1 - w)

theorem mass_upper {w c : ℝ} (hw : w ≤ 1) (hc : c ≤ 1) : mass w c ≤ 1 := by
  unfold mass
  nlinarith [mul_nonneg (sub_nonneg.mpr hw) (sub_nonneg.mpr hc)]

section Geometry
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

def row (h v : E) (r : ℝ) := h + r • (v - h)

theorem effective_row (h v : E) (w c : ℝ) :
    let near := (1 - w) • h + w • v
    near + c • (v - near) = row h v (mass w c) := by
  dsimp [row, mass]
  module

theorem row_distance (h v : E) (r t : ℝ) :
    ‖row h v r - row h v t‖ ^ 2 = (r - t)^2 * ‖v - h‖^2 := by
  have hsub : row h v r - row h v t = (r - t) • (v - h) := by
    unfold row
    module
  rw [hsub, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]

theorem clamp_distance (h v : E) (r : ℝ) :
    ‖row h v (max 0 r) - row h v r‖ ^ 2 = (max 0 (-r))^2 * ‖v - h‖^2 := by
  rw [row_distance]
  rcases le_total 0 r with hr | hr
  · rw [max_eq_right hr, max_eq_left (neg_nonpos.mpr hr), sub_self]
  · rw [max_eq_left hr, max_eq_right (neg_nonneg.mpr hr), zero_sub]

def segmentSet (h v : E) : Set E :=
  {x | ∃ t : ℝ, 0 ≤ t ∧ t ≤ 1 ∧ x = row h v t}

theorem projection_gap (h v : E) (r t : ℝ) (ht : 0 ≤ t) :
    ‖row h v r - row h v (max 0 r)‖ ^ 2 + ‖row h v (max 0 r) - row h v t‖ ^ 2 ≤
    ‖row h v r - row h v t‖ ^ 2 := by
  rw [row_distance, row_distance, row_distance, ← add_mul]
  apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
  rcases le_total 0 r with hr | hr
  · rw [max_eq_right hr, sub_self, zero_pow (by decide : 2 ≠ 0), zero_add]
  · rw [max_eq_left hr]
    nlinarith [mul_nonpos_of_nonpos_of_nonneg hr ht]

/-- The projection is unique as a point, including when both endpoints coincide. -/
theorem projection (h v : E) {r : ℝ} (hr : r ≤ 1) :
    let x := row h v r
    let p := row h v (max 0 r)
    p ∈ segmentSet h v ∧ ∀ y ∈ segmentSet h v,
      ‖x - p‖ ≤ ‖x - y‖ ∧ (‖x - p‖ = ‖x - y‖ ↔ p = y) := by
  refine ⟨⟨max 0 r, le_max_left _ _, max_le zero_le_one hr, rfl⟩, ?_⟩
  rintro y ⟨t, ht, _, rfl⟩
  have gap := projection_gap h v r t ht
  constructor
  · nlinarith [sq_nonneg ‖row h v (max 0 r) - row h v t‖,
      norm_nonneg (row h v r - row h v t)]
  · constructor
    · intro he
      apply sub_eq_zero.mp
      apply norm_eq_zero.mp
      apply sq_eq_zero_iff.mp
      rw [he] at gap
      linarith [sq_nonneg ‖row h v (max 0 r) - row h v t‖]
    · intro he
      rw [he]

end Geometry

section Loss
variable {I : Type*} [Fintype I]

def loss (x y : I → ℝ) := ∑ i, (x i - y i)^2
def alignment (h v y : I → ℝ) := ∑ i, (v i - h i) * (h i - y i)

/-- Exact advantage of the signed row over clamping, at any mass. -/
theorem saving (h v y : I → ℝ) (r : ℝ) :
    let u := max 0 (-r)
    loss (row h v (max 0 r)) y - loss (row h v r) y =
      u * (2 * alignment h v y - u * loss v h) := by
  dsimp only [loss, alignment]
  rw [← Finset.sum_sub_distrib, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib,
      Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  simp only [row, Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
  rcases le_total 0 r with hr | hr
  · rw [max_eq_right hr, max_eq_left (neg_nonpos.mpr hr)]
    ring
  · rw [max_eq_left hr, max_eq_right (neg_nonneg.mpr hr)]
    ring

theorem improves_iff (h v y : I → ℝ) (r : ℝ) :
    loss (row h v r) y < loss (row h v (max 0 r)) y ↔
      r < 0 ∧ (-r) * loss v h < 2 * alignment h v y := by
  rw [← sub_pos, saving]
  rcases lt_or_ge r 0 with hr | hr
  · rw [max_eq_right (neg_nonneg.mpr hr.le), and_iff_right hr, ← mul_zero (-r), mul_lt_mul_left (neg_pos.mpr hr),
        sub_pos]
  · simp [max_eq_left (neg_nonpos.mpr hr), not_lt.mpr hr]

theorem sharp_threshold (h v y : I → ℝ) {r : ℝ} (hr : r < 0) (hd : 0 < loss v h) :
    let cutoff := 2 * alignment h v y / loss v h
    (loss (row h v r) y < loss h y ↔ -r < cutoff) ∧
    (loss (row h v r) y = loss h y ↔ -r = cutoff) := by
  have base : row h v (max 0 r) = h := by simp [row, max_eq_left hr.le]
  have gain := saving h v y r
  dsimp only at gain
  rw [base, max_eq_right (neg_nonneg.mpr hr.le)] at gain
  constructor
  · have test := improves_iff h v y r
    rw [base, and_iff_right hr] at test
    exact test.trans (lt_div_iff₀ hd).symm
  · rw [eq_comm, ← sub_eq_zero, gain, mul_eq_zero, or_iff_right (neg_pos.mpr hr).ne',
        sub_eq_zero, eq_div_iff hd.ne', eq_comm]

end Loss
end
end CausalRow

#print axioms CausalRow.mass_upper
#print axioms CausalRow.effective_row
#print axioms CausalRow.row_distance
#print axioms CausalRow.clamp_distance
#print axioms CausalRow.projection_gap
#print axioms CausalRow.projection
#print axioms CausalRow.saving
#print axioms CausalRow.improves_iff
#print axioms CausalRow.sharp_threshold
