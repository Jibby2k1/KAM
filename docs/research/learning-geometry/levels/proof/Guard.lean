import Levels
open Finset Real
noncomputable section
namespace Hinge
variable {I : Type} [Fintype I] [Nonempty I] {z : I → ℝ} {l h τ a : ℝ}

theorem guarded_difference (d : Two z l h) (hv : variance z ≤ τ)
    (a : ℝ) {i j : I} (hi : z i = l) (hj : z j = h) :
    edit τ a z j - edit τ a z i = (h-l) + a * pool z l * (h-l) := by
  rw [edit, edit, output, output, residual, residual, slope, if_neg hv.not_gt,
    hi, hj, (hinges d).1, (hinges d).2]
  ring

theorem guarded_changes (d : Two z l h) (hv : variance z ≤ τ) (ha : a ≠ 0) :
    weight (edit τ a z) ≠ weight z := by
  obtain ⟨i,hi⟩ := d.low
  obtain ⟨j,hj⟩ := d.high
  have hn := mul_ne_zero (mul_ne_zero ha (pool_pair d).1.ne') (sub_pos.mpr d.lt).ne'
  intro he
  obtain ⟨c,hc⟩ := (equal_iff _ _).mp he
  have hd := guarded_difference d hv a hi hj
  rw [hc, hc, hi, hj] at hd
  exact hn (by linarith)

theorem exact_dichotomy (d : Two z l h) (τ a : ℝ) :
    weight (edit τ a z) = weight z ↔ a = 0 ∨ τ < variance z := by
  constructor
  · intro he
    by_cases ha : a = 0
    · exact Or.inl ha
    · exact Or.inr (lt_of_not_ge fun hv => guarded_changes d hv ha he)
  · rintro (rfl|hv)
    · rw [show edit τ 0 z = z by funext i; simp [edit, output]]
    · exact two_unchanged d hv a

def tiny (b : Bool) : ℝ := if b then 1 / 10^10 else 0

theorem tiny_levels : Two tiny 0 (1 / 10^10) := by
  refine ⟨by norm_num, ⟨false,rfl⟩, ⟨true,rfl⟩, ?_⟩
  intro b
  cases b <;> simp [tiny]

theorem tiny_variance : 0 < variance tiny ∧ variance tiny ≤ cutoff := by
  obtain ⟨hp,hq,hs⟩ := pool_pair tiny_levels
  have hu : pool tiny 0 * pool tiny (1/10^10) ≤ 1 :=
    (mul_le_mul (show pool tiny 0 ≤ 1 by linarith)
      (show pool tiny (1/10^10) ≤ 1 by linarith) hq.le zero_le_one).trans_eq (one_mul _)
  rw [two_variance tiny_levels]
  refine ⟨mul_pos (mul_pos hp hq) (pow_pos (by norm_num) _), ?_⟩
  apply (mul_le_mul_of_nonneg_right hu (sq_nonneg _)).trans
  norm_num [cutoff]

theorem tiny_changes (ha : a ≠ 0) : weight (edit cutoff a tiny) ≠ weight tiny :=
  guarded_changes tiny_levels tiny_variance.2 ha

#print axioms guarded_difference
#print axioms guarded_changes
#print axioms exact_dichotomy
#print axioms tiny_levels
#print axioms tiny_variance
#print axioms tiny_changes

end Hinge
