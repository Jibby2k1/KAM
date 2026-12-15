import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace Balance
-- One (i,j) entry of the balance identity for one score.
-- qj is the raw query coordinate, wj the residual, ki the key coordinate.
-- h is (Vᵀ d)_i where d is the preactivation adjoint.
theorem entry (ki qj wj h : ℝ) :
    (ki+h)*qj - ki*(qj+wj) + ki*wj = h*qj := by ring
theorem accumulated {ι : Type} (s : Finset ι) (k q w h : ι → ℝ) :
    (∑ a ∈ s, (k a + h a)*q a) - (∑ a ∈ s, k a*(q a+w a)) +
    (∑ a ∈ s, k a*w a) = ∑ a ∈ s, h a*q a := by
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun a _ => entry (k a) (q a) (w a) (h a)
theorem recover {E : Type} (v : E ≃ E) (d combined : E)
    (h : combined = v d) : v.symm combined = d := by
  rw [h, v.symm_apply_apply]
end Balance
#print axioms Balance.entry
#print axioms Balance.accumulated
#print axioms Balance.recover
