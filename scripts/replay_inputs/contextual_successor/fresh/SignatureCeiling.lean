import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace SignatureCeiling

/-- Adding mass from a group improves the read exactly when the group's label
fraction exceeds the current aggregate fraction, assuming positive denominators. -/
theorem improves_iff (hit total frac delta : ℝ)
    (ht : 0 < total) (hd : 0 < delta) :
    hit / total ≤ (hit + delta * frac) / (total + delta) ↔ hit / total ≤ frac := by
  rw [div_le_div_iff₀ ht (add_pos ht hd), div_le_iff₀ ht]
  have h : (hit + delta * frac) * total - hit * (total + delta) =
      delta * (frac * total - hit) := by ring
  constructor
  · intro hgain
    have hp : 0 ≤ delta * (frac * total - hit) := by linarith only [h,hgain]
    exact sub_nonneg.mp (nonneg_of_mul_nonneg_right hp hd)
  · intro hgain
    have hp : 0 ≤ delta * (frac * total - hit) :=
      mul_nonneg hd.le (sub_nonneg.mpr hgain)
    linarith only [h,hp]

end SignatureCeiling

#print axioms SignatureCeiling.improves_iff
