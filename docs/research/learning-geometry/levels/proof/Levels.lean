import Row
noncomputable section
namespace Hinge
open Finset Real
variable {I : Type} [Fintype I]

def pool (z : I → ℝ) (v : ℝ) := ∑ i, if z i = v then weight z i else 0

structure Two (z : I → ℝ) (l h : ℝ) : Prop where
  lt : l < h
  low : ∃ i, z i = l
  high : ∃ i, z i = h
  covers : ∀ i, z i = l ∨ z i = h

variable {z : I → ℝ} {l h : ℝ}

theorem pooled (d : Two z l h) (f : ℝ → ℝ) :
    avg z f = pool z l * f l + pool z h * f h := by
  simp only [avg, pool, sum_mul, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rcases d.covers i with hi|hi <;> simp [hi, d.lt.ne, d.lt.ne']

variable [Nonempty I]

theorem pool_pos (z : I → ℝ) (v : ℝ) (hv : ∃ i, z i = v) : 0 < pool z v := by
  obtain ⟨i,hi⟩ := hv
  apply sum_pos'
  · intro j _
    split
    · exact (positive z _).le
    · exact le_rfl
  · exact ⟨i, mem_univ _, by simp [hi, positive]⟩

theorem pool_pair (d : Two z l h) :
    0 < pool z l ∧ 0 < pool z h ∧ pool z l + pool z h = 1 := by
  refine ⟨pool_pos z l d.low, pool_pos z h d.high, ?_⟩
  simpa [avg, mass] using (pooled d (fun _ => 1)).symm

theorem centered_pair (d : Two z l h) :
    l - center z = -(pool z h) * (h-l) ∧
    h - center z = pool z l * (h-l) := by
  have hm : center z = pool z l * l + pool z h * h := pooled d id
  have hp := (pool_pair d).2.2
  constructor
  · rw [hm, show pool z l = 1 - pool z h by linarith]
    ring
  · rw [hm, show pool z h = 1 - pool z l by linarith]
    ring

theorem hinges (d : Two z l h) :
    pos (l - center z) = 0 ∧ pos (h - center z) = pool z l * (h-l) := by
  obtain ⟨hp,hq,_⟩ := pool_pair d
  have hd := sub_pos.mpr d.lt
  rw [(centered_pair d).1, (centered_pair d).2, pos, pos]
  exact ⟨max_eq_right (mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hq.le) hd.le),
    max_eq_left (mul_pos hp hd).le⟩

theorem two_variance (d : Two z l h) :
    variance z = pool z l * pool z h * (h-l)^2 := by
  rw [variance, pooled d, (centered_pair d).1, (centered_pair d).2]
  have hs := (pool_pair d).2.2
  rw [show pool z l = 1 - pool z h by linarith]
  ring

theorem two_energy (d : Two z l h) : energy z = pool z l * variance z := by
  rw [energy, pooled d, (hinges d).1, (hinges d).2, two_variance d]
  ring

theorem two_slope (d : Two z l h) {τ : ℝ} (hv : τ < variance z) :
    slope τ z = pool z l := by
  obtain ⟨hp,hq,_⟩ := pool_pair d
  have vp : 0 < variance z := by
    rw [two_variance d]
    exact mul_pos (mul_pos hp hq) (pow_pos (sub_pos.mpr d.lt) _)
  rw [slope, if_pos hv, two_energy d, mul_div_cancel_right₀ _ vp.ne']

theorem common_shift (d : Two z l h) {τ : ℝ} (hv : τ < variance z) (a : ℝ) (i : I) :
    edit τ a z i = z i + a * (pool z l * pool z h * (h-l)) := by
  rw [edit, output, residual, two_slope d hv]
  rcases d.covers i with hi|hi
  · rw [hi, (hinges d).1, (centered_pair d).1]
    ring
  · rw [hi, (hinges d).2, (centered_pair d).2]
    have hs := (pool_pair d).2.2
    rw [show pool z h = 1 - pool z l by linarith]
    ring

theorem two_unchanged (d : Two z l h) {τ : ℝ} (hv : τ < variance z) (a : ℝ) :
    weight (edit τ a z) = weight z :=
  (equal_iff _ _).mpr ⟨_, common_shift d hv a⟩

#print axioms pooled
#print axioms pool_pos
#print axioms pool_pair
#print axioms centered_pair
#print axioms hinges
#print axioms two_variance
#print axioms two_energy
#print axioms two_slope
#print axioms common_shift
#print axioms two_unchanged

end Hinge
