import RobustWriteGap
import TiltRange

namespace KAM.RobustWriteGap

open scoped BigOperators

variable {I E : Type*} [Fintype I] [Nonempty I] [NormedAddCommGroup E] [NormedSpace ℝ E]

omit [Nonempty I] in
private theorem centered_write (p : I → ℝ) (v : I → E) (c : E)
    (hs : ∑ i, p i = 1) : write p (fun i => v i-c) = write p v-c := by
  simp only [write,smul_sub,Finset.sum_sub_distrib,← Finset.sum_smul,hs,one_smul]

/-- The head write changes by at most the centered value radius times the
sharp score envelope, plus the uniform drift in values or post-O writes. -/
theorem sharp_centered_tilt_write_drift (p d : I → ℝ) (v v' : I → E)
    (center : E) (omega radius drift : ℝ)
    (ho : 0 ≤ omega) (hr : 0 ≤ radius) (hp : ∀ i, 0 ≤ p i)
    (hs : ∑ i, p i = 1) (hd : ∀ i j, d i - d j ≤ omega)
    (hv : ∀ i, ‖v i-center‖ ≤ radius) (he : ∀ i, ‖v i-v' i‖ ≤ drift) :
    ‖write p v - write (tilt p d) v'‖ ≤
      radius * (2*(Real.exp (omega/2)-1)/(Real.exp (omega/2)+1)) + drift := by
  let z := ∑ j, p j * Real.exp (d j)
  have hz : 0 < z := by
    obtain ⟨j,hj,hjp⟩ : ∃ j ∈ Finset.univ, 0 < p j := by
      by_contra hn
      push_neg at hn
      have hzero : (∑ j, p j) = 0 := Finset.sum_eq_zero fun j hj =>
        le_antisymm (hn j hj) (hp j)
      linarith
    exact lt_of_lt_of_le (mul_pos hjp (Real.exp_pos _))
      (Finset.single_le_sum (fun k _ => mul_nonneg (hp k) (Real.exp_pos _).le) hj)
  have hnonneg : ∀ i, 0 ≤ tilt p d i := fun i =>
    div_nonneg (mul_nonneg (hp i) (Real.exp_pos _).le) hz.le
  have hsum : ∑ i, tilt p d i = 1 := by
    simp only [tilt, div_eq_mul_inv, ← Finset.sum_mul]
    exact mul_inv_cancel₀ hz.ne'
  have refined := RobustTilt.sharp_tilt_oscillation p d omega ho hp hs hd
  simp_rw [show RobustTilt.tilted p d = tilt p d by rfl, abs_sub_comm (tilt p d _)] at refined
  have bound := write_drift p (tilt p d) (fun i => v i-center) (fun i => v' i-center) radius drift
    hnonneg hsum hv (fun i => by simpa only [sub_sub_sub_cancel_right] using he i)
  rw [centered_write p v center hs, centered_write (tilt p d) v' center hsum,
    sub_sub_sub_cancel_right] at bound
  exact bound.trans (add_le_add_right (mul_le_mul_of_nonneg_left refined hr) drift)

end KAM.RobustWriteGap

#print axioms KAM.RobustWriteGap.sharp_centered_tilt_write_drift
