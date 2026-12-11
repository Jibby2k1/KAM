import OlderReadGeometry
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.NormNum

open scoped BigOperators

namespace OlderReadGeometry

/-- Two strictly positive gaps on mirrored queries are impossible for
any fixed linear rescaling. -/
theorem linear_mirror_obstruction {ι : Type*} [Fintype ι]
    (q w gain : ι → ℝ) :
    ¬ (0 < gap q w gain (fun _ => 1) ∧
       0 < gap (fun i => -q i) w gain (fun _ => 1)) := by
  rw [linear_mirror]
  intro h
  linarith [h.1, h.2]

/-- Two coordinates suffice for one shared signed gate to rank the same
key first on two opposing queries. Its gains can lie strictly in
the bounded range used by the decoder. -/
theorem bounded_signed_mirror_witness (f : ℝ → ℝ)
    (odd : ∀ x, f (-x) = -f x) (pos : 0 < f 1) :
    ∃ q w gain : Fin 2 → ℝ,
      (∀ i, |gain i| < 1) ∧
      0 < gap q w gain f ∧
      0 < gap (fun i => -q i) w gain f := by
  let q : Fin 2 → ℝ := fun _ => 1
  let w : Fin 2 → ℝ := fun i => if i = 0 then 1 else -1
  let gain : Fin 2 → ℝ := fun i => w i / 2
  refine ⟨q, w, gain, ?_, ?_, ?_⟩
  · intro i
    rw [abs_lt]
    by_cases hi : i = 0 <;> norm_num [gain, w, hi]
  · unfold gap
    rw [Fin.sum_univ_two]
    norm_num [q, w, gain]
    linarith
  · unfold gap
    rw [Fin.sum_univ_two]
    simp only [q, odd]
    norm_num [w, gain]
    linarith

#print axioms linear_mirror_obstruction
#print axioms bounded_signed_mirror_witness

end OlderReadGeometry
