import Ray
noncomputable section
namespace Conditional
open Real Finset Bound
variable {I E J : Type} [Fintype I] [Fintype E] [Fintype J]

/-- Terms with zero true probability have zero weight. -/
def kl (Q : Law I) (p : I → ℝ) := ∑ i, Q.q i * (log (Q.q i) - log (p i))

theorem kl_term (q p : ℝ) (hq : 0 ≤ q) (hp : 0 < p) :
    q - p ≤ q * (log q - log p) := by
  rcases hq.eq_or_lt with h|h
  · rw [← h]
    simp [hp.le]
  · have hl := log_le_sub_one_of_pos (div_pos hp h)
    rw [log_div hp.ne' h.ne'] at hl
    have hu := mul_le_mul_of_nonneg_left hl h.le
    rw [mul_sub q (p/q), mul_div_cancel₀ _ h.ne', mul_one] at hu
    linarith

theorem kl_nonnegative (Q : Law I) (p : I → ℝ) (hp : ∀ i, 0 < p i)
    (hn : ∑ i, p i = 1) : 0 ≤ kl Q p := by
  have h := sum_le_sum (s := univ) (fun i _ => kl_term _ _ (Q.nonneg i) (hp i))
  rw [sum_sub_distrib, Q.mass, hn, sub_self] at h
  exact h

theorem kl_gain (Q : Law I) (P : Forecast I) (x : I → ℝ) :
    saving Q P x = kl Q P.p - kl Q (tilt P x) := by
  rw [← log_change, kl, kl, ← sum_sub_distrib]
  apply sum_congr rfl
  intro y _
  dsimp only
  ring

theorem dual_upper [Nonempty I] (Q : Law I) (P : Forecast I)
    (A : E → I → ℝ) (W : Weights E J) {r : E → J → ℝ} (h : probabilities r) :
    saving Q P (assignment A W r) ≤ min (predictable Q P.p A) (kl Q P.p) := by
  refine le_min (assignment_log_bound Q P A W h) ?_
  rw [kl_gain]
  exact sub_le_self _ (kl_nonnegative Q _
      (fun i => mul_pos (P.pos i) (exp_pos _)) (normalized P _))

theorem shortfall (Q : Law I) (P : Forecast I) (A : E → I → ℝ) (x : I → ℝ) :
    hindsight Q P.p A - saving Q P x =
      2 * (∑ e, cancel Q (score P.p (A e))) +
      (predictable Q P.p A - projected Q P.p x) + divergence P x := by
  rw [← gap, expected_decomposition]
  ring

#print axioms kl_term
#print axioms kl_nonnegative
#print axioms kl_gain
#print axioms dual_upper
#print axioms shortfall

end Conditional
