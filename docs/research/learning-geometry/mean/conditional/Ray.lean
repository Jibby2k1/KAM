import Gain
noncomputable section
namespace Conditional
open Real Finset Bound Filter Topology
variable {I E J : Type} [Fintype I] [Fintype E] [Fintype J]

def ray (x : I → ℝ) (t : ℝ) (i : I) := t * x i

theorem partition_derivative (P : Forecast I) (x : I → ℝ) :
    HasDerivAt (fun t => partition P (ray x t)) (∑ i, P.p i * x i) 0 := by
  apply HasDerivAt.fun_sum (u := univ)
  intro i _
  simpa only [ray, zero_mul, exp_zero, one_mul] using
    (((hasDerivAt_id' (0 : ℝ)).mul_const (x i)).exp.const_mul (P.p i))

theorem gain_derivative (P : Forecast I) (x : I → ℝ) (y : I) :
    HasDerivAt (fun t => gain P (ray x t) y) (align y P.p x) 0 := by
  have z : partition P (ray x 0) = 1 := by simp [partition, ray, P.mass]
  have hp := (partition_derivative P x).log (z.trans_ne one_ne_zero)
  simpa only [gain, align, ray, z, div_one, one_mul] using
    (((hasDerivAt_id' (0 : ℝ)).mul_const (x y)).fun_sub hp)

theorem conditional_derivative (Q : Law I) (P : Forecast I) (x : I → ℝ) :
    HasDerivAt (fun t => saving Q P (ray x t)) (projected Q P.p x) 0 := by
  rw [← mean_alignment]
  exact HasDerivAt.fun_sum (u := univ)
    (fun y _ => (gain_derivative P x y).const_mul (Q.q y))

theorem positive_step {f : ℝ → ℝ} {d : ℝ} (h : HasDerivAt f d 0)
    (h0 : f 0 = 0) (hd : 0 < d) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < t ∧ t < 1 ∧ 0 < f t := by
  have hpos : ∀ᶠ u in 𝓝 d, 0 < u := Ioi_mem_nhds hd
  have ht : ∀ᶠ t in 𝓝[>] (0 : ℝ), t ∈ Set.Ioo (0 : ℝ) 1 := Ioo_mem_nhdsGT zero_lt_one
  apply ((h.tendsto_slope_zero_right.eventually hpos).and ht).mono
  rintro t ⟨h1,h2,h3⟩
  simp only [smul_eq_mul, zero_add, h0, sub_zero] at h1
  refine ⟨h2, h3, ?_⟩
  by_contra! hbad
  exact h1.not_ge (mul_nonpos_of_nonneg_of_nonpos (inv_pos.mpr h2).le hbad)

omit [Fintype I] in
theorem scale_edit (A : E → I → ℝ) (g : E → ℝ) (t : ℝ) :
    edit A (fun e => t * g e) = ray (edit A g) t := by
  funext i
  simp only [edit, ray, Finset.mul_sum, mul_assoc]

omit [Fintype E] in
theorem scale_allowed {g : E → ℝ} (h : allowed g) {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    allowed (fun e => t * g e) := by
  intro e
  rw [abs_mul, abs_of_nonneg h0]
  exact (mul_le_mul_of_nonneg_left (h e) h0).trans (by simpa using h1)

theorem positive_oracle_steps (Q : Law I) (P : Forecast I) (A : E → I → ℝ)
    (h : 0 < predictable Q P.p A) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < t ∧ t < 1 ∧
      0 < saving Q P (ray (edit A (oracle Q P.p A)) t) := by
  have d := conditional_derivative Q P (edit A (oracle Q P.p A))
  rw [← mean_alignment, oracle_attains] at d
  have hz (x : I → ℝ) : ray x 0 = fun _ => 0 := by funext i; simp [ray]
  exact positive_step d (by rw [hz, neutral]) h

theorem attainable_iff [Nonempty I] (Q : Law I) (P : Forecast I)
    (A : E → I → ℝ) (W : Weights E J) :
    (∃ r : E → J → ℝ, probabilities r ∧ 0 < saving Q P (assignment A W r)) ↔
    0 < predictable Q P.p A := by
  constructor
  · rintro ⟨r,hr,hg⟩
    exact lt_of_lt_of_le hg (assignment_log_bound Q P A W hr)
  · intro h
    obtain ⟨t,h0,h1,hg⟩ := (positive_oracle_steps Q P A h).exists
    obtain ⟨r,hr,he⟩ := realize W (scale_allowed (oracle_allowed Q P.p A) h0.le h1.le)
    refine ⟨r,hr,?_⟩
    rw [assignment_edit, he, scale_edit]
    exact hg

#print axioms partition_derivative
#print axioms gain_derivative
#print axioms conditional_derivative
#print axioms positive_step
#print axioms scale_edit
#print axioms scale_allowed
#print axioms positive_oracle_steps
#print axioms attainable_iff

end Conditional
