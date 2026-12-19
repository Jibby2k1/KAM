import Cancellation
noncomputable section
namespace Conditional
open Real Finset Bound
variable {I E J : Type} [Fintype I] [Fintype E] [Fintype J]

def saving (Q : Law I) (P : Forecast I) (x : I → ℝ) := avg Q (gain P x)

theorem log_change (Q : Law I) (P : Forecast I) (x : I → ℝ) :
    avg Q (fun y => log (tilt P x y) - log (P.p y)) = saving Q P x := by
  simp only [log_gain, saving]

theorem expected_decomposition (Q : Law I) (P : Forecast I) (x : I → ℝ) :
    saving Q P x = projected Q P.p x - divergence P x := by
  unfold saving
  rw [← mean_alignment]
  simp only [avg, decomposition, mul_sub, sum_sub_distrib, ← sum_mul, Q.mass, one_mul]

theorem paid_bound (Q : Law I) (P : Forecast I) (A : E → I → ℝ)
    {g : E → ℝ} (h : allowed g) :
    saving Q P (edit A g) ≤ predictable Q P.p A - divergence P (edit A g) := by
  rw [expected_decomposition]
  exact sub_le_sub (projected_bound Q P.p A h) le_rfl

variable [Nonempty I]

theorem assignment_log_bound (Q : Law I) (P : Forecast I) (A : E → I → ℝ)
    (W : Weights E J) {r : E → J → ℝ} (h : probabilities r) :
    saving Q P (assignment A W r) ≤ predictable Q P.p A := by
  rw [assignment_edit]
  obtain ⟨y⟩ := ‹Nonempty I›
  exact (paid_bound Q P A (effective_allowed W h)).trans
    (sub_le_self _ (divergence_nonneg P _ y))

omit [Nonempty I] in
theorem calibrated_exact (Q : Law I) (P : Forecast I) (x : I → ℝ) (h : Q.q = P.p) :
    saving Q P x = -divergence P x := by
  rw [expected_decomposition]
  simp [projected, h]

theorem calibrated_nonpositive (Q : Law I) (P : Forecast I) (x : I → ℝ) (h : Q.q = P.p) :
    saving Q P x ≤ 0 := by
  obtain ⟨y⟩ := ‹Nonempty I›
  rw [calibrated_exact Q P x h]
  exact neg_nonpos.mpr (divergence_nonneg P x y)

def slack (P : Forecast I) (x : I → ℝ) (i : I) :=
  P.p i * (exp (gain P x i) - (gain P x i + 1))

theorem slack_sum (P : Forecast I) (x : I → ℝ) :
    ∑ i, slack P x i = divergence P x := by
  have neg (i : I) : log (P.p i) - log (tilt P x i) = -(gain P x i) := by
    rw [← log_gain P x i, neg_sub]
  have h := normalized P x
  unfold tilt at h
  simp only [slack, divergence, neg, mul_sub, mul_add, mul_one, mul_neg,
    sum_sub_distrib, sum_add_distrib, sum_neg_distrib, h, P.mass]
  ring

theorem zero_cost (P : Forecast I) (x : I → ℝ) :
    divergence P x = 0 ↔ ∃ c, ∀ i, x i = c := by
  have h (i : I) (_ : i ∈ univ) : 0 ≤ slack P x i :=
    mul_nonneg (P.pos i).le (sub_nonneg.mpr (add_one_le_exp _))
  constructor
  · intro hzero
    rw [← slack_sum, sum_eq_zero_iff_of_nonneg h] at hzero
    refine ⟨log (partition P x), ?_⟩
    intro i
    by_contra hn
    have hn' : gain P x i ≠ 0 := sub_ne_zero.mpr hn
    have hp : 0 < slack P x i := mul_pos (P.pos i) (sub_pos.mpr (add_one_lt_exp hn'))
    exact hp.ne' (hzero i (mem_univ i))
  · rintro ⟨c,hc⟩
    have hp : partition P x = exp c := by simp only [partition, hc, ← sum_mul, P.mass, one_mul]
    rw [← slack_sum]
    simp [slack, gain, hc, hp]

theorem calibrated_equality (Q : Law I) (P : Forecast I) (x : I → ℝ) (h : Q.q = P.p) :
    saving Q P x = 0 ↔ ∃ c, ∀ i, x i = c := by
  rw [calibrated_exact Q P x h, neg_eq_zero, zero_cost]

omit [Nonempty I] in
theorem neutral (Q : Law I) (P : Forecast I) : saving Q P (fun _ => 0) = 0 := by
  have z : partition P (fun _ => 0) = 1 := by simp [partition, P.mass]
  simp [saving, avg, gain, z]

#print axioms log_change
#print axioms expected_decomposition
#print axioms paid_bound
#print axioms assignment_log_bound
#print axioms calibrated_exact
#print axioms calibrated_nonpositive
#print axioms slack_sum
#print axioms zero_cost
#print axioms calibrated_equality
#print axioms neutral

end Conditional
