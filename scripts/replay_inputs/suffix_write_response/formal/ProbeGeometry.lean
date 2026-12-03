import SuffixResponse
import Mathlib.Analysis.InnerProductSpace.Orthonormal
import Mathlib.Analysis.InnerProductSpace.Dual
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Abel

namespace KAM.SuffixWriteResponse

variable {ι E : Type*} [Fintype ι] [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def synthesis (e : ι → E) (a : ι → ℝ) : E := ∑ i, a i • e i

noncomputable def probeProjection (e : ι → E) (g : E) : E :=
  synthesis e (fun i => inner ℝ g (e i))

noncomputable def measuredProbe (e : ι → E) (F : E → ℝ) (x : E) (dose : ℝ) : E :=
  synthesis e (fun i => odd F x (dose • e i)/dose)

theorem synthesis_norm_square (e : ι → E) (orth : Orthonormal ℝ e) (a : ι → ℝ) :
    ‖synthesis e a‖^2 = ∑ i, (a i)^2 := by
  rw [← real_inner_self_eq_norm_sq]
  unfold synthesis
  rw [orth.inner_sum]
  simp [pow_two]

theorem synthesis_in_span (e : ι → E) (a : ι → ℝ) :
    synthesis e a ∈ Submodule.span ℝ (Set.range e) :=
  (Submodule.span ℝ (Set.range e)).sum_mem fun i _ =>
    (Submodule.span ℝ (Set.range e)).smul_mem _ (Submodule.subset_span ⟨i,rfl⟩)

theorem projected_response_on_span (e : ι → E) (orth : Orthonormal ℝ e) (g v : E)
    (hv : v ∈ Submodule.span ℝ (Set.range e)) :
    inner ℝ g v = inner ℝ (probeProjection e g) v := by
  let K := (innerSL ℝ (g-probeProjection e g)).toLinearMap
  have span_le : Submodule.span ℝ (Set.range e) ≤ LinearMap.ker K := by
    rw [Submodule.span_le]
    rintro _ ⟨i,rfl⟩
    apply LinearMap.mem_ker.mpr
    change inner ℝ (g-probeProjection e g) (e i) = 0
    rw [inner_sub_left, ← real_inner_comm (probeProjection e g) (e i)]
    unfold probeProjection synthesis
    rw [orth.inner_right_sum _ (Finset.mem_univ i)]
    exact sub_self _
  have z := LinearMap.mem_ker.mp (span_le hv)
  change inner ℝ (g-probeProjection e g) v = 0 at z
  exact sub_eq_zero.mp (by simpa only [inner_sub_left] using z)

theorem projected_norm_pythagorean (e : ι → E) (orth : Orthonormal ℝ e) (g : E) :
    ‖g‖^2 = ‖probeProjection e g‖^2 + ‖g-probeProjection e g‖^2 := by
  let Pg := probeProjection e g
  have mem : Pg ∈ Submodule.span ℝ (Set.range e) := synthesis_in_span e _
  have orthogonal : inner ℝ Pg (g-Pg) = 0 := by
    rw [real_inner_comm,inner_sub_left,projected_response_on_span e orth g Pg mem,sub_self]
  calc
    _ = ‖Pg+(g-Pg)‖^2 := by rw [show Pg+(g-Pg)=g by abel]
    _ = _ := by rw [norm_add_sq_real,orthogonal]; ring

theorem projected_norm_le_full (e : ι → E) (orth : Orthonormal ℝ e) (g : E) :
    ‖probeProjection e g‖ ≤ ‖g‖ := by
  apply le_of_sq_le_sq _ (norm_nonneg _)
  rw [projected_norm_pythagorean e orth g]
  exact le_add_of_nonneg_right (sq_nonneg _)

theorem best_unit_response_in_span (e : ι → E) (orth : Orthonormal ℝ e) (g : E) :
    (∀ u ∈ Submodule.span ℝ (Set.range e), ‖u‖ ≤ 1 →
       |inner ℝ g u| ≤ ‖probeProjection e g‖) ∧
    (∃ u ∈ Submodule.span ℝ (Set.range e), ‖u‖ ≤ 1 ∧
       inner ℝ g u = ‖probeProjection e g‖) := by
  let P := probeProjection e g
  have mem : P ∈ Submodule.span ℝ (Set.range e) := synthesis_in_span e _
  constructor
  · intro u hu hn
    rw [projected_response_on_span e orth g u hu]
    exact (abs_real_inner_le_norm P u).trans (mul_le_of_le_one_right (norm_nonneg _) hn)
  · by_cases h : ‖P‖ = 0
    · refine ⟨0,Submodule.zero_mem _,by simp,?_⟩
      change inner ℝ g 0 = ‖P‖
      rw [inner_zero_right,h]
    · have pos := lt_of_le_of_ne (norm_nonneg P) (fun eq => h eq.symm)
      let u := ‖P‖⁻¹ • P
      have hu : u ∈ Submodule.span ℝ (Set.range e) := Submodule.smul_mem _ _ mem
      refine ⟨u,hu,?_ ,?_⟩
      · change ‖‖P‖⁻¹ • P‖ ≤ 1
        rw [norm_smul,Real.norm_of_nonneg (inv_nonneg.mpr pos.le),inv_mul_cancel₀ h]
      · rw [projected_response_on_span e orth g u hu]
        change inner ℝ P (‖P‖⁻¹ • P) = ‖P‖
        rw [real_inner_smul_right,real_inner_self_eq_norm_mul_norm,← mul_assoc,inv_mul_cancel₀ h,one_mul]

theorem uniform_coordinate_error_bound (e : ι → E) (orth : Orthonormal ℝ e)
    (a b : ι → ℝ) (ε : ℝ) (hε : 0 ≤ ε) (bound : ∀ i, |a i-b i| ≤ ε) :
    ‖synthesis e a-synthesis e b‖ ≤ Real.sqrt (Fintype.card ι) * ε := by
  have hsub : synthesis e a-synthesis e b = synthesis e (fun i => a i-b i) := by
    simp only [synthesis,sub_smul,Finset.sum_sub_distrib]
  rw [hsub]
  apply le_of_sq_le_sq _ (by positivity)
  rw [synthesis_norm_square e orth,mul_pow,Real.sq_sqrt (by positivity)]
  calc
    _ ≤ ∑ _ : ι, ε^2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [← sq_abs (a i-b i)]
      exact pow_le_pow_left₀ (abs_nonneg _) (bound i) 2
    _ = _ := by simp [nsmul_eq_mul]

theorem equal_dose_probe_projection_error (e : ι → E) (orth : Orthonormal ℝ e) (F : E → ℝ)
    (x g : E) (dose L : ℝ) (hd : 0 < dose) (hL : 0 ≤ L)
    (bound : ∀ i, |odd F x (dose • e i)-inner ℝ g (dose • e i)| ≤ L*dose^2/2) :
    ‖measuredProbe e F x dose-probeProjection e g‖ ≤ Real.sqrt (Fintype.card ι)*(L*dose/2) := by
  apply uniform_coordinate_error_bound e orth _ _ _ (by positivity)
  intro i
  have h := bound i
  rw [real_inner_smul_right] at h
  have eq : (odd F x (dose • e i)/dose-inner ℝ g (e i)) =
      (odd F x (dose • e i)-dose*inner ℝ g (e i))/dose := by field_simp
  rw [eq,abs_div,abs_of_nonneg hd.le]
  apply (div_le_iff₀ hd).2
  exact h.trans_eq (by ring)

theorem equal_dose_full_norm_lower_certificate (e : ι → E) (orth : Orthonormal ℝ e)
    (F : E → ℝ) (x g : E) (dose L : ℝ) (hd : 0 < dose) (hL : 0 ≤ L)
    (bound : ∀ i, |odd F x (dose • e i)-inner ℝ g (dose • e i)| ≤ L*dose^2/2) :
    ‖measuredProbe e F x dose‖ - Real.sqrt (Fintype.card ι)*(L*dose/2) ≤ ‖g‖ := by
  have cert := equal_dose_probe_projection_error e orth F x g dose L hd hL bound
  have reverse := norm_sub_norm_le (measuredProbe e F x dose) (probeProjection e g)
  linarith only [reverse,cert,projected_norm_le_full e orth g]

theorem equal_dose_probes_with_segment_derivative (e : ι → E) (orth : Orthonormal ℝ e) (F : E → ℝ)
    (x g : E) (dose L : ℝ) (hd : 0 < dose) (hL : 0 ≤ L) (D : ι → ℝ → E →L[ℝ] ℝ)
    (continuousD : ∀ i, Continuous (D i))
    (derivative : ∀ i t, t ∈ Set.Icc (-1:ℝ) 1 →
      HasFDerivAt F (D i t) (x+t • (dose • e i)))
    (anchor : ∀ i q, D i 0 q = inner ℝ g q)
    (bound : ∀ i t, t ∈ Set.Icc (-1:ℝ) 1 → ‖D i t-D i 0‖ ≤ L*dose*|t|) :
    ‖measuredProbe e F x dose-probeProjection e g‖ ≤ Real.sqrt (Fintype.card ι)*(L*dose/2) ∧
      ∀ i, |bend F x (dose • e i)| ≤ L*dose^2/2 := by
  have per (i : ι) :
      |odd F x (dose • e i)-inner ℝ g (dose • e i)| ≤ L*dose^2/2 ∧
      |bend F x (dose • e i)| ≤ L*dose^2/2 := by
    have norm_u : ‖dose • e i‖ = dose := by
      rw [norm_smul,Real.norm_of_nonneg hd.le,orth.norm_eq_one,mul_one]
    have cert := same_recipient_derivative_lipschitz F x (dose • e i) L (D i)
      (continuousD i) (derivative i) (fun t ht => by rw [norm_u]; exact bound i t ht)
    rwa [norm_u,anchor] at cert
  exact ⟨equal_dose_probe_projection_error e orth F x g dose L hd hL (fun i => (per i).1),
    fun i => (per i).2⟩

end KAM.SuffixWriteResponse
