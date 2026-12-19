import Row
open Finset Real
noncomputable section
namespace Hinge

/-- Signed change in secant slope, multiplied by both interval lengths. -/
def bend (x y z : ℝ) (f : ℝ → ℝ) :=
  (y-x) * (f z - f y) - (z-y) * (f y - f x)

theorem affine_zero (x y z k c : ℝ) : bend x y z (fun u => k*u+c) = 0 := by
  unfold bend
  ring

theorem bend_output (x y z μ b a : ℝ) :
    bend x y z (output μ b a) = a * bend x y z (fun u => pos (u-μ)) := by
  unfold bend output residual
  ring

theorem bend_positive {x y z μ : ℝ} (hxy : x < y) (hyz : y < z)
    (hx : x < μ) (hz : μ < z) :
    0 < bend x y z (fun u => pos (u-μ)) := by
  simp only [bend, pos, max_eq_left (sub_nonneg.mpr hz.le),
    max_eq_right (sub_nonpos.mpr hx.le)]
  rcases le_total μ y with h|h
  · rw [max_eq_left (sub_nonneg.mpr h)]
    have hp := mul_pos (sub_pos.mpr hyz) (sub_pos.mpr hx)
    linarith
  · rw [max_eq_right (sub_nonpos.mpr h)]
    simpa using mul_pos (sub_pos.mpr hxy) (sub_pos.mpr hz)

theorem not_affine {x y z μ a : ℝ} (b k c : ℝ) (ha : a ≠ 0)
    (hxy : x < y) (hyz : y < z) (hx : x < μ) (hz : μ < z)
    (px : output μ b a x = k*x+c) (py : output μ b a y = k*y+c)
    (pz : output μ b a z = k*z+c) : False := by
  have he : bend x y z (output μ b a) = 0 := by
    rw [bend, px, py, pz]
    ring
  rw [bend_output] at he
  exact mul_ne_zero ha (bend_positive hxy hyz hx hz).ne' he

variable {I : Type} [Fintype I] [Nonempty I] {z : I → ℝ} {i j k : I}

theorem center_above (hlo : ∀ t, z i ≤ z t) (hlt : z i < z k) : z i < center z := by
  calc
    _ = ∑ t, weight z t * z i := by rw [← sum_mul, mass, one_mul]
    _ < _ := sum_lt_sum (fun t _ => mul_le_mul_of_nonneg_left (hlo t) (positive z _).le)
      ⟨k, mem_univ _, mul_lt_mul_of_pos_left hlt (positive z k)⟩

theorem center_below (hhi : ∀ t, z t ≤ z k) (hlt : z i < z k) : center z < z k := by
  calc
    _ < ∑ t, weight z t * z k :=
      sum_lt_sum (fun t _ => mul_le_mul_of_nonneg_left (hhi t) (positive z _).le)
        ⟨i, mem_univ _, mul_lt_mul_of_pos_left hlt (positive z i)⟩
    _ = z k := by rw [← sum_mul, mass, one_mul]

theorem three_distinct (hij : z i < z j) (hjk : z j < z k) (τ : ℝ)
    {a : ℝ} (ha : a ≠ 0) (s : ℝ) :
    weight (edit τ a z) ≠ weight (fun t => s * z t) := by
  obtain ⟨u,_,hmin⟩ := exists_min_image univ z univ_nonempty
  obtain ⟨v,_,hmax⟩ := exists_max_image univ z univ_nonempty
  have hu : z u < z j := lt_of_le_of_lt (hmin i (mem_univ _)) hij
  have hv : z j < z v := lt_of_lt_of_le hjk (hmax k (mem_univ _))
  have lo := center_above (fun t => hmin t (mem_univ _)) (hu.trans hv)
  have hi := center_below (fun t => hmax t (mem_univ _)) (hu.trans hv)
  intro hw
  obtain ⟨c,hc⟩ := (equal_iff _ _).mp hw
  exact not_affine (slope τ z) s c ha hu hv lo hi (hc u) (hc j) (hc v)

theorem three_changes (hij : z i < z j) (hjk : z j < z k) (τ : ℝ)
    {a : ℝ} (ha : a ≠ 0) : weight (edit τ a z) ≠ weight z := by
  simpa only [one_mul] using three_distinct hij hjk τ ha 1

#print axioms affine_zero
#print axioms bend_output
#print axioms bend_positive
#print axioms not_affine
#print axioms center_above
#print axioms center_below
#print axioms three_distinct
#print axioms three_changes

end Hinge
