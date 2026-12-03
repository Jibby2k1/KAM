import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.RadialRefitTangent

variable {ι κ κ' : Type*} [Fintype ι]

abbrev Scores (ι : Type*) := ι → ℝ

noncomputable def mean (p f : Scores ι) : ℝ := ∑ i, p i * f i

noncomputable def center (p f : Scores ι) : Scores ι := fun i => f i - mean p f

noncomputable def innerW (p f g : Scores ι) : ℝ := ∑ i, p i * f i * g i

noncomputable def covariance (p f g : Scores ι) : ℝ := innerW p (center p f) (center p g)

noncomputable def scoreSpan (p : Scores ι) (keys : κ → Scores ι) : Submodule ℝ (Scores ι) :=
  Submodule.span ℝ (Set.range fun j => center p (keys j))

def OrthogonalTo (p : Scores ι) (X : Submodule ℝ (Scores ι)) (r : Scores ι) : Prop :=
  ∀ v ∈ X, innerW p r v = 0

def IsProjection (p : Scores ι) (X : Submodule ℝ (Scores ι)) (h s : Scores ι) : Prop :=
  s ∈ X ∧ OrthogonalTo p X (h - s)

def probTangent (p s : Scores ι) : Scores ι := fun i => p i * s i

noncomputable def read (prob values : Scores ι) : ℝ := ∑ i, prob i * values i

noncomputable def fisher (p d : Scores ι) : ℝ := ∑ i, d i ^ 2 / p i

private theorem innerW_comm (p f g : Scores ι) : innerW p f g = innerW p g f := by
  unfold innerW
  exact Finset.sum_congr rfl fun i _ => by ring

private theorem innerW_add_right (p f g h : Scores ι) :
    innerW p f (g + h) = innerW p f g + innerW p f h := by
  simp only [innerW, Pi.add_apply, mul_add, Finset.sum_add_distrib]

private theorem innerW_sub_right (p f g h : Scores ι) :
    innerW p f (g - h) = innerW p f g - innerW p f h := by
  simp only [innerW, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]

private theorem innerW_sub_left (p f g h : Scores ι) :
    innerW p (f - g) h = innerW p f h - innerW p g h := by
  rw [innerW_comm, innerW_sub_right, innerW_comm p h f, innerW_comm p h g]

private theorem innerW_add_left (p f g h : Scores ι) :
    innerW p (f + g) h = innerW p f h + innerW p g h := by
  rw [innerW_comm, innerW_add_right, innerW_comm p h f, innerW_comm p h g]

private theorem innerW_const_right (p f : Scores ι) (c : ℝ) :
    innerW p f (fun _ => c) = mean p f * c := by
  simp only [innerW, mean, Finset.sum_mul]

private noncomputable def against (p f : Scores ι) : Scores ι →ₗ[ℝ] ℝ where
  toFun g := innerW p f g
  map_add' := innerW_add_right p f
  map_smul' a g := by
    unfold innerW
    simp only [Pi.smul_apply, smul_eq_mul, Finset.mul_sum, RingHom.id_apply]
    exact Finset.sum_congr rfl fun i _ => by ring

private theorem span_orthogonal_iff (p r : Scores ι) (keys : κ → Scores ι) :
    OrthogonalTo p (scoreSpan p keys) r ↔ ∀ j, innerW p r (center p (keys j)) = 0 := by
  change (scoreSpan p keys ≤ LinearMap.ker (against p r)) ↔ _
  rw [scoreSpan, Submodule.span_le]
  constructor
  · intro h j
    exact LinearMap.mem_ker.mp (h ⟨j, rfl⟩)
  · rintro h v ⟨j, rfl⟩
    exact LinearMap.mem_ker.mpr (h j)

private theorem center_eq_sub (p f : Scores ι) :
    center p f = f - fun _ => mean p f := rfl

theorem mean_center (p f : Scores ι) (hp : ∑ i, p i = 1) : mean p (center p f) = 0 := by
  have factor : (∑ i, p i * mean p f) = mean p f := by
    rw [← Finset.sum_mul, hp, one_mul]
  change ∑ i, p i * (f i - mean p f) = 0
  simp only [mul_sub, Finset.sum_sub_distrib, factor]
  change mean p f - mean p f = 0
  exact sub_self _

theorem score_span_centered (p : Scores ι) (hp : ∑ i, p i = 1)
    (keys : κ → Scores ι) {v : Scores ι} (hv : v ∈ scoreSpan p keys) : mean p v = 0 := by
  have h : (∀ j, innerW p (fun _ => 1) (center p (keys j)) = 0) := by
    intro j
    simpa [innerW, mean] using mean_center p (keys j) hp
  simpa [innerW, mean] using ((span_orthogonal_iff p (fun _ => 1) keys).2 h) v hv

theorem energy_nonneg (p f : Scores ι) (hp : ∀ i, 0 ≤ p i) : 0 ≤ innerW p f f := by
  unfold innerW
  exact Finset.sum_nonneg fun i _ => by
    rw [mul_assoc]
    exact mul_nonneg (hp i) (mul_self_nonneg _)

theorem energy_zero_iff (p f : Scores ι) (hp : ∀ i, 0 < p i) : innerW p f f = 0 ↔ f = 0 := by
  have h : ∀ i ∈ (Finset.univ : Finset ι), 0 ≤ p i * f i * f i := by
    intro i _
    rw [mul_assoc]
    exact mul_nonneg (hp i).le (mul_self_nonneg _)
  constructor
  · intro hz
    have hs := (Finset.sum_eq_zero_iff_of_nonneg h).1 hz
    funext i
    have hi := hs i (Finset.mem_univ i)
    rw [mul_assoc, mul_eq_zero, mul_eq_zero] at hi
    exact (hi.resolve_left (hp i).ne').elim id id
  · rintro rfl
    simp [innerW]

theorem covariance_diagonal_null_iff (p f : Scores ι) (positive : ∀ i, 0 < p i)
    (normalized : ∑ i, p i = 1) :
    covariance p f f = 0 ↔ ∃ c : ℝ, ∀ i, f i = c := by
  rw [covariance, energy_zero_iff p _ positive]
  constructor
  · intro h
    refine ⟨mean p f, fun i => sub_eq_zero.mp ?_⟩
    exact congrFun h i
  · rintro ⟨c,hc⟩
    have h : f = fun _ => c := funext hc
    rw [h]
    funext i
    simp [center, mean, ← Finset.sum_mul, normalized]

private theorem centered_residual_mean (p h s : Scores ι) (normalized : ∑ i, p i = 1)
    (keys : κ → Scores ι) (hs : s ∈ scoreSpan p keys) : mean p (center p h - s) = 0 := by
  simp only [mean, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]
  change mean p (center p h) - mean p s = 0
  rw [mean_center p h normalized, score_span_centered p normalized keys hs, sub_self]

theorem centered_value_read_tangent (p h s v : Scores ι) (normalized : ∑ i, p i = 1)
    (keys : κ → Scores ι) (hs : s ∈ scoreSpan p keys) :
    read (probTangent p (center p h) - probTangent p s) v =
      innerW p (center p h - s) (center p v) := by
  rw [center_eq_sub p v, innerW_sub_right, innerW_const_right,
    centered_residual_mean p h s normalized keys hs, zero_mul, sub_zero]
  unfold read probTangent innerW
  simp only [Pi.sub_apply, mul_sub]

theorem moment_constraints_iff_projection (p h s : Scores ι) (normalized : ∑ i, p i = 1)
    (keys : κ → Scores ι) (hs : s ∈ scoreSpan p keys) :
    (∀ j, read (probTangent p (center p h) - probTangent p s) (keys j) = 0) ↔
      IsProjection p (scoreSpan p keys) (center p h) s := by
  change _ ↔ s ∈ scoreSpan p keys ∧ _
  rw [and_iff_right hs, span_orthogonal_iff]
  exact forall_congr' fun j => by rw [centered_value_read_tangent p h s (keys j) normalized keys hs]

theorem projection_unique (p h s t : Scores ι) (positive : ∀ i, 0 < p i)
    (X : Submodule ℝ (Scores ι)) (hs : IsProjection p X h s) (ht : IsProjection p X h t) : s = t := by
  have mem : s - t ∈ X := X.sub_mem hs.1 ht.1
  have he : (h - t) - (h - s) = s - t := by
    funext i
    simp only [Pi.sub_apply]
    ring
  have energy : innerW p (s - t) (s - t) = 0 := by
    rw [← he, innerW_sub_left]
    rw [← he] at mem
    rw [ht.2 _ mem, hs.2 _ mem, sub_self]
  exact sub_eq_zero.mp ((energy_zero_iff p _ positive).1 energy)

theorem matched_velocity_unique_same_span (p h s t : Scores ι) (positive : ∀ i, 0 < p i)
    (normalized : ∑ i, p i = 1) (keys : κ → Scores ι) (other : κ' → Scores ι)
    (heq : scoreSpan p keys = scoreSpan p other)
    (hs : s ∈ scoreSpan p keys) (ht : t ∈ scoreSpan p other)
    (hm : ∀ j, read (probTangent p (center p h) - probTangent p s) (keys j) = 0)
    (hn : ∀ j, read (probTangent p (center p h) - probTangent p t) (other j) = 0) : s = t := by
  have ps := (moment_constraints_iff_projection p h s normalized keys hs).1 hm
  have pt := (moment_constraints_iff_projection p h t normalized other ht).1 hn
  rw [← heq] at pt
  exact projection_unique p _ s t positive _ ps pt

omit [Fintype ι] in
theorem probability_tangent_difference (p h s : Scores ι) :
    probTangent p h - probTangent p s = probTangent p (h - s) := by
  funext i
  simp [probTangent, mul_sub]

theorem probability_tangent_zero_total (p h s : Scores ι) (normalized : ∑ i, p i = 1)
    (keys : κ → Scores ι) (hs : s ∈ scoreSpan p keys) :
    ∑ i, (probTangent p (center p h) - probTangent p s) i = 0 := by
  rw [probability_tangent_difference]
  exact centered_residual_mean p h s normalized keys hs

theorem fixed_values_read_tangent (p h s v : Scores ι) :
    read (probTangent p h - probTangent p s) v = innerW p (h - s) v := by
  rw [probability_tangent_difference]
  rfl

theorem projection_value_visibility (p h s v u : Scores ι) (X : Submodule ℝ (Scores ι))
    (hs : IsProjection p X h s) (hu : u ∈ X) :
    read (probTangent p h - probTangent p s) v = innerW p (h - s) (v - u) := by
  rw [fixed_values_read_tangent, innerW_sub_right, hs.2 u hu, sub_zero]

theorem projection_pythagorean (p h s : Scores ι) (X : Submodule ℝ (Scores ι))
    (hs : IsProjection p X h s) :
    innerW p h h = innerW p s s + innerW p (h - s) (h - s) := by
  have hz := hs.2 s hs.1
  have hc := innerW_comm p s (h - s)
  nth_rewrite 1 2 [show h = s + (h - s) by abel]
  rw [innerW_add_left, innerW_add_right, innerW_add_right, hc, hz]
  ring

theorem score_read_attains_residual_energy (p h s : Scores ι) (X : Submodule ℝ (Scores ι))
    (hs : IsProjection p X h s) :
    read (probTangent p h - probTangent p s) h = innerW p (h - s) (h - s) :=
  projection_value_visibility p h s h s X hs hs.1

theorem fisher_tangent_energy (p h s : Scores ι) (positive : ∀ i, 0 < p i) :
    fisher p (probTangent p h - probTangent p s) = innerW p (h - s) (h - s) := by
  rw [probability_tangent_difference]
  unfold fisher probTangent innerW
  exact Finset.sum_congr rfl fun i _ => by
    field_simp [ne_of_gt (positive i)]

private noncomputable def weightedEuclid (p : Scores ι) : Scores ι →ₗ[ℝ] EuclideanSpace ℝ ι where
  toFun x := WithLp.toLp 2 fun i => Real.sqrt (p i) * x i
  map_add' x y := by
    apply PiLp.ext
    intro i
    change Real.sqrt (p i) * (x i + y i) = Real.sqrt (p i) * x i + Real.sqrt (p i) * y i
    exact mul_add _ _ _
  map_smul' c x := by
    apply PiLp.ext
    intro i
    change Real.sqrt (p i) * (c * x i) = c * (Real.sqrt (p i) * x i)
    ring

private theorem inner_weighted_euclid (p f g : Scores ι) (hp : ∀ i, 0 ≤ p i) :
    inner ℝ (weightedEuclid p f) (weightedEuclid p g) = innerW p f g := by
  rw [PiLp.inner_apply, innerW]
  apply Finset.sum_congr rfl
  intro i _
  rw [RCLike.inner_apply]
  change (√(p i) * g i) * (√(p i) * f i) = p i * f i * g i
  calc
    _ = √(p i)^2 * f i * g i := by ring
    _ = _ := by rw [Real.sq_sqrt (hp i)]

theorem projection_exists_unique (p h : Scores ι) (positive : ∀ i, 0 < p i)
    (X : Submodule ℝ (Scores ι)) : ∃! s, IsProjection p X h s := by
  let T := weightedEuclid p
  let W := X.map T
  have star_mem : W.starProjection (T h) ∈ W := (W.orthogonalProjection (T h)).property
  obtain ⟨s, hs, he⟩ := Submodule.mem_map.mp star_mem
  have projection : IsProjection p X h s := by
    refine ⟨hs, fun v hv => ?_⟩
    have gap := Submodule.sub_starProjection_mem_orthogonal (K := W) (T h)
    have orth := (Submodule.mem_orthogonal W _).mp gap (T v)
      (Submodule.mem_map.mpr ⟨v, hv, rfl⟩)
    rw [← he, ← map_sub, inner_weighted_euclid p v (h - s) fun i => (positive i).le] at orth
    exact (innerW_comm p (h - s) v).trans orth
  exact ⟨s, projection, fun t ht => projection_unique p h t s positive X ht projection⟩

theorem weighted_cauchy_schwarz_sq (p f g : Scores ι) (hp : ∀ i, 0 ≤ p i) :
    innerW p f g ^ 2 ≤ innerW p f f * innerW p g g := by
  have key (x y : Scores ι) :
      (∑ i, (√(p i) * x i) * (√(p i) * y i)) = innerW p x y := by
    unfold innerW
    apply Finset.sum_congr rfl
    intro i _
    calc
      _ = √(p i)^2 * x i * y i := by ring
      _ = _ := by rw [Real.sq_sqrt (hp i)]
  have squared (x : Scores ι) : (∑ i, (√(p i) * x i)^2) = innerW p x x := by
    simpa only [pow_two] using key x x
  simpa only [key f g, squared f, squared g] using
    Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset ι)
      (fun i => √(p i) * f i) (fun i => √(p i) * g i)

theorem residual_value_sensitivity (p h s v u : Scores ι) (X : Submodule ℝ (Scores ι))
    (hs : IsProjection p X h s) (hu : u ∈ X) (hp : ∀ i, 0 ≤ p i) :
    read (probTangent p h - probTangent p s) v ^ 2 ≤
      innerW p (h - s) (h - s) * innerW p (v - u) (v - u) := by
  rw [projection_value_visibility p h s v u X hs hu]
  exact weighted_cauchy_schwarz_sq p _ _ hp

theorem zero_residual_iff_in_score_space (p h s : Scores ι) (positive : ∀ i, 0 < p i)
    (X : Submodule ℝ (Scores ι)) (hs : IsProjection p X h s) :
    innerW p (h - s) (h - s) = 0 ↔ h ∈ X := by
  rw [energy_zero_iff p _ positive, sub_eq_zero]
  constructor
  · rintro rfl
    exact hs.1
  · intro hX
    have self : IsProjection p X h h := by
      refine ⟨hX, fun v _ => ?_⟩
      simp [innerW]
    exact projection_unique p h h s positive X self hs

theorem best_unit_signed_value (p h s : Scores ι) (positive : ∀ i, 0 < p i) (different : h ≠ s) :
    let d := probTangent p h - probTangent p s
    let E := innerW p (h - s) (h - s)
    (∀ v, innerW p v v ≤ 1 → read d v ^ 2 ≤ E) ∧
    (∃ v, innerW p v v = 1 ∧ read d v = √E ∧ read d (-v) = -√E) := by
  let r := h - s
  let E := innerW p r r
  have Enonneg : 0 ≤ E := energy_nonneg p r fun i => (positive i).le
  have Epos : 0 < E := lt_of_le_of_ne Enonneg fun h0 =>
    different (sub_eq_zero.mp ((energy_zero_iff p r positive).1 h0.symm))
  have hsqrt : √E ≠ 0 := (Real.sqrt_ne_zero').2 Epos
  have square := Real.sq_sqrt Enonneg
  have scale (f g : Scores ι) (c : ℝ) : innerW p f (c • g) = c * innerW p f g := by
    exact (against p f).map_smul c g
  constructor
  · intro v hv
    rw [fixed_values_read_tangent]
    exact (weighted_cauchy_schwarz_sq p r v (fun i => (positive i).le)).trans
      (mul_le_of_le_one_right Enonneg hv)
  · let v : Scores ι := (√E)⁻¹ • r
    have scale_left : innerW p v v = (√E)⁻¹ * ((√E)⁻¹ * E) := by
      dsimp only [v]
      rw [scale, innerW_comm p ((√E)⁻¹ • r) r, scale]
    have vEnergy : innerW p v v = 1 := by
      rw [scale_left]
      field_simp [hsqrt]
      exact square.symm
    have weighted : innerW p r v = √E := by
      dsimp only [v]
      rw [scale]
      change (√E)⁻¹ * E = √E
      field_simp [hsqrt]
      nlinarith only [square]
    refine ⟨v,vEnergy, ?_,?_⟩
    · rw [fixed_values_read_tangent]
      exact weighted
    · rw [fixed_values_read_tangent]
      change innerW p r (-v) = -√E
      rw [← neg_one_smul ℝ v, scale, weighted, neg_one_mul]

theorem independent_centered_keys_positive [Fintype κ] (p : Scores ι)
    (keys : κ → Scores ι) (positive : ∀ i, 0 < p i)
    (basis : LinearIndependent ℝ (fun j => center p (keys j))) (coeff : κ → ℝ)
    (nonzero : coeff ≠ 0) :
    let v := ∑ j, coeff j • center p (keys j)
    0 < innerW p v v := by
  dsimp only
  apply lt_of_le_of_ne (energy_nonneg p _ fun i => (positive i).le)
  intro hz
  have hv := (energy_zero_iff p _ positive).1 hz.symm
  exact nonzero (funext ((Fintype.linearIndependent_iff.mp basis) coeff hv))

noncomputable def normalizedTilt (p : Scores ι) (eta : ι → ℝ → ℝ) (t : ℝ) : Scores ι :=
  fun i => (p i * Real.exp (eta i t)) / ∑ j, p j * Real.exp (eta j t)

theorem normalized_tilt_has_derivative (p h : Scores ι) (eta : ι → ℝ → ℝ)
    (normalized : ∑ i, p i = 1) (anchor : ∀ i, eta i 0 = 0)
    (velocity : ∀ i, HasDerivAt (eta i) (h i) 0) (i : ι) :
    HasDerivAt (fun t => normalizedTilt p eta t i) (probTangent p (center p h) i) 0 := by
  have state (j : ι) :
      HasDerivAt (fun t => p j * Real.exp (eta j t)) (p j * h j) 0 := by
    simpa only [anchor, Real.exp_zero, one_mul] using (velocity j).exp.const_mul (p j)
  have mass_deriv :
      HasDerivAt (fun t => ∑ j, p j * Real.exp (eta j t)) (mean p h) 0 :=
    HasDerivAt.fun_sum fun j _ => state j
  have mass_at_zero : (∑ j, p j * Real.exp (eta j 0)) = 1 := by
    simpa only [anchor, Real.exp_zero, mul_one] using normalized
  have divide := (state i).div mass_deriv (by rw [mass_at_zero]; norm_num)
  simpa only [normalizedTilt, probTangent, center, anchor,
    Real.exp_zero, mul_one, one_pow, div_one, mul_sub, normalized] using divide

theorem fixed_value_path_has_derivative (P Q : ℝ → Scores ι) (dP dQ v : Scores ι)
    (hP : ∀ i, HasDerivAt (fun t => P t i) (dP i) 0)
    (hQ : ∀ i, HasDerivAt (fun t => Q t i) (dQ i) 0) :
    HasDerivAt (fun t => read (P t - Q t) v) (read (dP - dQ) v) 0 :=
  HasDerivAt.fun_sum fun i _ => ((hP i).sub (hQ i)).mul_const (v i)

open Filter Topology in
theorem differentiable_moment_refit_projects (p h s : Scores ι) (keys : κ → Scores ι)
    (eta theta : ι → ℝ → ℝ) (normalized : ∑ i, p i = 1)
    (anchorP : ∀ i, eta i 0 = 0) (anchorQ : ∀ i, theta i 0 = 0)
    (speedP : ∀ i, HasDerivAt (eta i) (h i) 0)
    (speedQ : ∀ i, HasDerivAt (theta i) (s i) 0)
    (in_span : center p s ∈ scoreSpan p keys)
    (moments : ∀ j, (fun t => read (normalizedTilt p eta t - normalizedTilt p theta t) (keys j))
                      =ᶠ[𝓝 0] fun _ => 0) :
    IsProjection p (scoreSpan p keys) (center p h) (center p s) := by
  apply (moment_constraints_iff_projection p h (center p s) normalized keys in_span).1
  intro j
  have hP := normalized_tilt_has_derivative p h eta normalized anchorP speedP
  have hQ := normalized_tilt_has_derivative p s theta normalized anchorQ speedQ
  have actual := fixed_value_path_has_derivative _ _ _ _ (keys j) hP hQ
  exact actual.unique ((hasDerivAt_const 0 (0 : ℝ)).congr_of_eventuallyEq (moments j))

theorem exact_affine_values_preserved [Fintype κ] (a b : Scores ι) (keys : κ → Scores ι)
    (normalized : (∑ i, a i) = ∑ i, b i)
    (matched : ∀ j, read a (keys j) = read b (keys j)) (c : ℝ) (coeff : κ → ℝ) :
    read a (fun i => c + ∑ j, coeff j * keys j i) =
    read b (fun i => c + ∑ j, coeff j * keys j i) := by
  have calcRead (x : Scores ι) :
      read x (fun i => c + ∑ j, coeff j * keys j i) =
        (∑ i, x i) * c + ∑ j, coeff j * read x (keys j) := by
    unfold read
    simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul]
    congr 1
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro j _
    apply Finset.sum_congr rfl
    intro i _
    ring
  simp only [calcRead, normalized, matched]

theorem raw_score_read_attains_energy (p h s : Scores ι) (normalized : ∑ i, p i = 1)
    (keys : κ → Scores ι) (hs : IsProjection p (scoreSpan p keys) (center p h) s) :
    read (probTangent p (center p h) - probTangent p s) h =
      innerW p (center p h - s) (center p h - s) := by
  rw [centered_value_read_tangent p h s h normalized keys hs.1]
  rw [← fixed_values_read_tangent]
  exact score_read_attains_residual_energy p (center p h) s _ hs

end KAM.RadialRefitTangent
