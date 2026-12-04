import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Algebra.BigOperators.Module
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact centered linear-mass tilt on one fixed finite selected bank. -/

open scoped BigOperators

namespace KAM.CenteredLinearMassTilt

variable {I V : Type*}

noncomputable def scalarMean (s : Finset I) (p g : I → ℝ) : ℝ :=
  ∑ i ∈ s, p i * g i

noncomputable def centered (s : Finset I) (p g : I → ℝ) (i : I) : ℝ :=
  g i - scalarMean s p g

noncomputable def massFactor (β : ℝ) (h : I → ℝ) (i : I) : ℝ :=
  1 + β * h i

noncomputable def logTilt (β : ℝ) (h : I → ℝ) (i : I) : ℝ :=
  Real.log (massFactor β h i)

noncomputable def linearMass (s : Finset I) (p g : I → ℝ) (β : ℝ) (i : I) : ℝ :=
  p i * massFactor β (centered s p g) i

noncomputable def bankSoftmax (s : Finset I) (logits : I → ℝ) (i : I) : ℝ := by
  classical
  exact if i ∈ s then Real.exp (logits i) / (∑ j ∈ s, Real.exp (logits j)) else 0

theorem centered_mean_zero (s : Finset I) (p g : I → ℝ) (normalized : ∑ i ∈ s, p i = 1) :
    scalarMean s p (centered s p g) = 0 := by
  simp only [scalarMean, centered, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, normalized, one_mul, sub_self]

theorem linear_mass_total (s : Finset I) (p g : I → ℝ) (β : ℝ) (normalized : ∑ i ∈ s, p i = 1) :
    ∑ i ∈ s, linearMass s p g β i = 1 := by
  have expand (i : I) : linearMass s p g β i = p i + β * (p i * centered s p g i) := by
    unfold linearMass massFactor
    ring
  simp only [expand, Finset.sum_add_distrib, ← Finset.mul_sum, normalized]
  rw [← scalarMean, centered_mean_zero s p g normalized, mul_zero, add_zero]

theorem logmass_softmax_equals_linear_mass (s : Finset I) (p g : I → ℝ) (β : ℝ)
    (normalized : ∑ i ∈ s, p i = 1) (positive : ∀ i ∈ s, 0 < p i)
    (feasible : ∀ i ∈ s, 0 < massFactor β (centered s p g) i) {i : I} (hi : i ∈ s) :
    bankSoftmax s (fun j => Real.log (p j) + logTilt β (centered s p g) j) i = linearMass s p g β i := by
  have weight_on (j : I) (hj : j ∈ s) :
      Real.exp (Real.log (p j) + logTilt β (centered s p g) j) = linearMass s p g β j := by
    simp only [logTilt, Real.exp_add, Real.exp_log (positive j hj), Real.exp_log (feasible j hj), linearMass]
  have total : (∑ j ∈ s, Real.exp (Real.log (p j) + logTilt β (centered s p g) j)) = 1 := by
    rw [Finset.sum_congr rfl weight_on, linear_mass_total s p g β normalized]
  simp only [bankSoftmax, if_pos hi, total, div_one, weight_on i hi]

/-- All and only the selected bank receives mass. There is no route selection in this statement. -/
theorem logmass_softmax_support (s : Finset I) (p g : I → ℝ) (β : ℝ)
    (normalized : ∑ i ∈ s, p i = 1) (positive : ∀ i ∈ s, 0 < p i)
    (feasible : ∀ i ∈ s, 0 < massFactor β (centered s p g) i) (i : I) :
    0 < bankSoftmax s (fun j => Real.log (p j) + logTilt β (centered s p g) j) i ↔ i ∈ s := by
  classical
  by_cases hi : i ∈ s
  · rw [logmass_softmax_equals_linear_mass s p g β normalized positive feasible hi]
    exact ⟨fun _ => hi, fun _ => mul_pos (positive i hi) (feasible i hi)⟩
  · simp [bankSoftmax, hi]


/-- The same tilt can be added to arbitrary original logits with this fixed-bank softmax. -/
theorem tilt_original_logits (s : Finset I) (stock g : I → ℝ) (β : ℝ) {i : I} (hi : i ∈ s)
    (feasible : ∀ j ∈ s, 0 < massFactor β (centered s (bankSoftmax s stock) g) j) :
    bankSoftmax s (fun j => stock j + logTilt β (centered s (bankSoftmax s stock) g) j) i =
      linearMass s (bankSoftmax s stock) g β i := by
  let Z := ∑ j ∈ s, Real.exp (stock j)
  have Zpos : 0 < Z := Finset.sum_pos (fun j _ => Real.exp_pos (stock j)) ⟨i, hi⟩
  have prob (j : I) (hj : j ∈ s) : bankSoftmax s stock j = Real.exp (stock j) / Z := by
    simp only [bankSoftmax, if_pos hj, Z]
  have norm : (∑ j ∈ s, bankSoftmax s stock j) = 1 := by
    rw [Finset.sum_congr rfl prob]
    simp only [div_eq_mul_inv, ← Finset.sum_mul]
    exact mul_inv_cancel₀ Zpos.ne'
  have numerator (j : I) (hj : j ∈ s) :
      Real.exp (stock j + logTilt β (centered s (bankSoftmax s stock) g) j) =
      linearMass s (bankSoftmax s stock) g β j * Z := by
    simp only [Real.exp_add, logTilt, Real.exp_log (feasible j hj), linearMass]
    rw [prob j hj, mul_right_comm, div_mul_cancel₀ _ Zpos.ne']
  have unchanged :
      (∑ j ∈ s, Real.exp (stock j + logTilt β (centered s (bankSoftmax s stock) g) j)) = Z := by
    rw [Finset.sum_congr rfl numerator, ← Finset.sum_mul, linear_mass_total s _ g β norm, one_mul]
  rw [bankSoftmax, if_pos hi, unchanged, numerator i hi, mul_div_cancel_right₀ _ Zpos.ne']

section Module
variable [AddCommGroup V] [Module ℝ V]

noncomputable def readout (s : Finset I) (p : I → ℝ) (v : I → V) : V :=
  ∑ i ∈ s, p i • v i

noncomputable def covariance (s : Finset I) (p g : I → ℝ) (v : I → V) : V :=
  ∑ i ∈ s, (p i * centered s p g i) • v i

theorem covariance_as_centered_product (s : Finset I) (p g : I → ℝ) (v : I → V) :
    covariance s p g v = (∑ i ∈ s, (p i * g i) • v i) - scalarMean s p g • readout s p v := by
  have term (i : I) :
      (p i * centered s p g i) • v i =
        (p i * g i) • v i - scalarMean s p g • (p i • v i) := by
    simp only [centered, mul_sub, sub_smul, smul_smul, mul_comm (scalarMean s p g) (p i)]
  simp only [covariance, term, Finset.sum_sub_distrib, ← Finset.smul_sum, readout]

theorem finite_linear_readout_shift (s : Finset I) (p g : I → ℝ) (β : ℝ) (v : I → V) :
    readout s (linearMass s p g β) v - readout s p v = β • covariance s p g v := by
  have term (i : I) :
      linearMass s p g β i • v i = p i • v i + β • ((p i * centered s p g i) • v i) := by
    rw [smul_smul, ← add_smul]
    congr 1
    unfold linearMass massFactor
    ring
  simp only [readout, term, Finset.sum_add_distrib, ← Finset.smul_sum, covariance]
  exact add_sub_cancel_left _ _

/-- A finite probability edit realizes β times the original covariance exactly. -/
theorem finite_log_tilt_readout_shift (s : Finset I) (p g : I → ℝ) (β : ℝ) (v : I → V)
    (normalized : ∑ i ∈ s, p i = 1) (positive : ∀ i ∈ s, 0 < p i)
    (feasible : ∀ i ∈ s, 0 < massFactor β (centered s p g) i) :
    readout s (bankSoftmax s (fun i => Real.log (p i) + logTilt β (centered s p g) i)) v -
        readout s p v = β • covariance s p g v := by
  have same : readout s (bankSoftmax s (fun i => Real.log (p i) + logTilt β (centered s p g) i)) v =
      readout s (linearMass s p g β) v := by
    apply Finset.sum_congr rfl
    intro i hi
    rw [logmass_softmax_equals_linear_mass s p g β normalized positive feasible hi]
  rw [same, finite_linear_readout_shift s p g β v]

end Module

noncomputable def oscillation (s : Finset I) (hs : s.Nonempty) (shift : I → ℝ) : ℝ :=
  s.sup' hs shift - s.inf' hs shift

theorem attained_log_tilt_oscillation (s : Finset I) (hs : s.Nonempty) (h : I → ℝ) {β : ℝ}
    (nonnegative : 0 ≤ β) (feasible : ∀ i ∈ s, 0 < massFactor β h i) :
    oscillation s hs (logTilt β h) =
      Real.log (1 + β * s.sup' hs h) - Real.log (1 + β * s.inf' hs h) := by
  obtain ⟨il, hil, hl⟩ := Finset.exists_mem_eq_inf' hs h
  obtain ⟨iu, hiu, hu⟩ := Finset.exists_mem_eq_sup' hs h
  have monotone_on (i j : I) (hi : i ∈ s) (hij : h i ≤ h j) : logTilt β h i ≤ logTilt β h j :=
    Real.log_le_log (feasible i hi) (by
      unfold massFactor
      exact add_le_add_left (mul_le_mul_of_nonneg_left hij nonnegative) 1)
  have lo : s.inf' hs (logTilt β h) = logTilt β h il :=
    le_antisymm (Finset.inf'_le _ hil)
      (Finset.le_inf' hs _ (fun i hi => monotone_on il i hil (hl ▸ Finset.inf'_le h hi)))
  have hi : s.sup' hs (logTilt β h) = logTilt β h iu :=
    le_antisymm (Finset.sup'_le hs _ (fun i hmem => monotone_on i iu hmem (hu ▸ Finset.le_sup' h hmem)))
      (Finset.le_sup' _ hiu)
  rw [oscillation, lo, hi, hl, hu]
  rfl

/-- A sharp score-radius feasibility criterion in terms of attained centered extrema. -/
theorem log_tilt_oscillation_le_iff (s : Finset I) (hs : s.Nonempty) (h : I → ℝ)
    {β R : ℝ} (nonnegative : 0 ≤ β) (feasible : ∀ i ∈ s, 0 < massFactor β h i) :
    oscillation s hs (logTilt β h) ≤ R ↔
      β * (s.sup' hs h - Real.exp R * s.inf' hs h) ≤ Real.exp R - 1 := by
  obtain ⟨il, hil, hl⟩ := Finset.exists_mem_eq_inf' hs h
  obtain ⟨iu, hiu, hu⟩ := Finset.exists_mem_eq_sup' hs h
  rw [attained_log_tilt_oscillation s hs h nonnegative feasible, hl, hu]
  have ha := feasible iu hiu
  have hb := feasible il hil
  change 0 < 1 + β * h iu at ha
  change 0 < 1 + β * h il at hb
  rw [← Real.log_div ha.ne' hb.ne', Real.log_le_iff_le_exp (div_pos ha hb), div_le_iff₀ hb]
  constructor <;> intro budget <;> nlinarith only [budget]

/-- On a two-valued feature, log score changes are an affine function of that feature. -/
theorem two_valued_log_tilt_affine (s : Finset I) (h : I → ℝ) (β l u : ℝ)
    (values : ∀ i ∈ s, h i = l ∨ h i = u) :
    ∃ a b : ℝ, ∀ i ∈ s, logTilt β h i = a * h i + b := by
  by_cases same : u = l
  · refine ⟨0, Real.log (1 + β * l), ?_⟩
    intro i hi
    have fixed : h i = l := (values i hi).elim id (fun eq => eq.trans same)
    simp [logTilt, massFactor, fixed]
  · let lo := Real.log (1 + β * l)
    let hi := Real.log (1 + β * u)
    let a := (hi - lo) / (u - l)
    refine ⟨a, lo - a * l, ?_⟩
    intro i hiMem
    rcases values i hiMem with low | high
    · simp only [logTilt, massFactor, low]
      change lo = a * l + (lo - a * l)
      ring
    · simp only [logTilt, massFactor, high]
      change hi = a * u + (lo - a * l)
      have span : a * (u - l) = hi - lo := div_mul_cancel₀ _ (sub_ne_zero.mpr same)
      linarith only [span, mul_sub a u l]

/-- Centering shifts the affine intercept only, so the conclusion also holds in the original feature. -/
theorem two_valued_centered_log_tilt_affine (s : Finset I) (p g : I → ℝ) (β l u : ℝ)
    (values : ∀ i ∈ s, g i = l ∨ g i = u) :
    ∃ a b : ℝ, ∀ i ∈ s, logTilt β (centered s p g) i = a * g i + b := by
  obtain ⟨a, b, affine⟩ := two_valued_log_tilt_affine s (centered s p g) β
    (l - scalarMean s p g) (u - scalarMean s p g) (by
      intro i hi
      rcases values i hi with h | h
      · exact Or.inl (congrArg (fun x => x - scalarMean s p g) h)
      · exact Or.inr (congrArg (fun x => x - scalarMean s p g) h))
  refine ⟨a, b - a * scalarMean s p g, ?_⟩
  intro i hi
  rw [affine i hi, centered]
  ring


noncomputable def toyP (i : Fin 3) : ℝ := if i = 1 then 1 / 2 else 1 / 4

def toyG (i : Fin 3) : ℝ := if i = 0 then 0 else if i = 1 then 1 else 3

/-- A nonbinary exact rational fixture. Three tilted masses sum to one, with the
    predicted readout change beta times covariance. -/
theorem three_level_rational_fixture :
    let s : Finset (Fin 3) := Finset.univ
    let q := linearMass s toyP toyG (1 / 2)
    q 0 = 3 / 32 ∧ q 1 = 7 / 16 ∧ q 2 = 15 / 32 ∧
      readout s q toyG - readout s toyP toyG = 19 / 32 := by
  have h20 : (2 : Fin 3) ≠ 0 := by decide
  have h21 : (2 : Fin 3) ≠ 1 := by decide
  norm_num [linearMass, massFactor, centered, scalarMean, readout, toyP, toyG, Fin.sum_univ_three, smul_eq_mul,
    h20, h21]

end KAM.CenteredLinearMassTilt

#print axioms KAM.CenteredLinearMassTilt.centered_mean_zero
#print axioms KAM.CenteredLinearMassTilt.linear_mass_total
#print axioms KAM.CenteredLinearMassTilt.logmass_softmax_equals_linear_mass
#print axioms KAM.CenteredLinearMassTilt.logmass_softmax_support
#print axioms KAM.CenteredLinearMassTilt.tilt_original_logits
#print axioms KAM.CenteredLinearMassTilt.covariance_as_centered_product
#print axioms KAM.CenteredLinearMassTilt.finite_linear_readout_shift
#print axioms KAM.CenteredLinearMassTilt.finite_log_tilt_readout_shift
#print axioms KAM.CenteredLinearMassTilt.attained_log_tilt_oscillation
#print axioms KAM.CenteredLinearMassTilt.log_tilt_oscillation_le_iff
#print axioms KAM.CenteredLinearMassTilt.two_valued_log_tilt_affine
#print axioms KAM.CenteredLinearMassTilt.two_valued_centered_log_tilt_affine
#print axioms KAM.CenteredLinearMassTilt.three_level_rational_fixture
