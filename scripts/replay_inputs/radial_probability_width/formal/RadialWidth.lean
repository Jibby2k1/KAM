import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Finite radial log-odds width and its sphere exception. -/

open Matrix
open scoped BigOperators

namespace KAM.RadialWidth

variable {D Q K : Type*} [Fintype D]

noncomputable def pair (M : Matrix D D ℝ) (x y : D → ℝ) : ℝ :=
  x ⬝ᵥ (M.mulVec y)

noncomputable def energy (M : Matrix D D ℝ) (x : D → ℝ) : ℝ :=
  pair M x x

noncomputable def radial (M : Matrix D D ℝ) (x y : D → ℝ) : ℝ :=
  -(energy M (x - y)) / 2

theorem metric_pair_comm (M : Matrix D D ℝ) (hM : M.IsSymm) (x y : D → ℝ) :
    pair M x y = pair M y x := by
  unfold pair
  calc
    x ⬝ᵥ M.mulVec y = Matrix.vecMul x M ⬝ᵥ y := Matrix.dotProduct_mulVec _ _ _
    _ = y ⬝ᵥ Matrix.vecMul x M := dotProduct_comm _ _
    _ = y ⬝ᵥ M.mulVec x := by rw [← Matrix.mulVec_transpose, hM]

theorem translated_energy (M : Matrix D D ℝ) (hM : M.IsSymm) (x y : D → ℝ) :
    energy M (x - y) = energy M x - 2 * pair M x y + energy M y := by
  unfold energy
  have h : pair M (x - y) (x - y) =
      pair M x x - pair M y x - (pair M x y - pair M y y) := by
    simp only [pair, Matrix.mulVec_sub, sub_dotProduct, dotProduct_sub]
  rw [h, metric_pair_comm M hM y x]
  ring

def differences (k : K → D → ℝ) (anchor : D → ℝ) : Matrix D K ℝ :=
  Matrix.of fun i j => k j i - anchor i

noncomputable def energyDifference (M : Matrix D D ℝ) (k : K → D → ℝ)
    (anchor : D → ℝ) : K → ℝ := fun j => energy M (k j) - energy M anchor

noncomputable def metricDifferences (M : Matrix D D ℝ) (k : K → D → ℝ)
    (anchor : D → ℝ) : Matrix D K ℝ :=
  Matrix.of fun i j => (M.mulVec (k j - anchor)) i

noncomputable def liftedQueries (q : Q → D → ℝ) : Matrix Q (D ⊕ Unit) ℝ :=
  Matrix.of fun i => Sum.elim (q i) (fun _ => 1)

noncomputable def appendRow (W : Matrix D K ℝ) (e : K → ℝ) : Matrix (D ⊕ Unit) K ℝ :=
  Matrix.of fun row j => Sum.elim (fun i => W i j) (fun _ => e j) row

noncomputable def radialAnchored (M : Matrix D D ℝ) (q : Q → D → ℝ)
    (k : K → D → ℝ) (anchor : D → ℝ) : Matrix Q K ℝ :=
  Matrix.of fun i j => radial M (q i) (k j) - radial M (q i) anchor

theorem radial_anchored_factor (M : Matrix D D ℝ) (hM : M.IsSymm)
    (q : Q → D → ℝ) (k : K → D → ℝ) (anchor : D → ℝ) :
    radialAnchored M q k anchor =
      liftedQueries q * appendRow (metricDifferences M k anchor)
        (fun j => -(energyDifference M k anchor j) / 2) := by
  ext i j
  simp only [radialAnchored, radial, Matrix.of_apply, translated_energy _ hM, Matrix.mul_apply,
    Fintype.sum_sum_type, liftedQueries, appendRow, Sum.elim_inl, Sum.elim_inr, one_mul,
    metricDifferences, Fintype.sum_unique, energyDifference]
  rw [← show pair M (q i) (k j - anchor) =
    ∑ a, q i a * (M.mulVec (k j - anchor)) a from rfl]
  simp only [pair, Matrix.mulVec_sub, dotProduct_sub]
  ring

theorem extra_keys_and_known_bias_cancel (M : Matrix D D ℝ)
    (q k a : D → ℝ) (bₖ bₐ rowGauge Z : ℝ) (hZ : Z ≠ 0) :
    Real.log (Real.exp (radial M q k + bₖ + rowGauge) / Z) -
      Real.log (Real.exp (radial M q a + bₐ + rowGauge) / Z) - (bₖ - bₐ) =
      radial M q k - radial M q a := by
  rw [Real.log_div (Real.exp_ne_zero _) hZ, Real.log_div (Real.exp_ne_zero _) hZ,
    Real.log_exp, Real.log_exp]
  ring

theorem full_column_rank_iff [Fintype K] (A : Matrix Q K ℝ) :
    A.rank = Fintype.card K ↔ Function.Injective A.mulVec := by
  classical
  change Module.finrank ℝ (LinearMap.range A.mulVecLin) = Fintype.card K ↔
    Function.Injective A.mulVecLin
  constructor
  · intro full
    have h := LinearMap.finrank_range_add_finrank_ker A.mulVecLin
    rw [full, Module.finrank_fintype_fun_eq_card] at h
    exact LinearMap.ker_eq_bot.mp (Submodule.finrank_eq_zero.mp (Nat.add_left_cancel
      (h.trans (Nat.add_zero _).symm)))
  · intro h
    rw [LinearMap.finrank_range_of_inj h, Module.finrank_fintype_fun_eq_card]

theorem full_row_rank_iff [Fintype Q] [Fintype K] (A : Matrix Q K ℝ) :
    A.rank = Fintype.card Q ↔ Function.Surjective A.mulVec := by
  change Module.finrank ℝ (LinearMap.range A.mulVecLin) = Fintype.card Q ↔
    Function.Surjective A.mulVecLin
  rw [← Module.finrank_fintype_fun_eq_card ℝ (η := Q), ← LinearMap.range_eq_top]
  constructor
  · exact Submodule.eq_top_of_finrank_eq
  · intro h
    rw [h]
    simp

theorem maximal_rank_product_iff [Fintype K] (A : Matrix Q D ℝ) (B : Matrix D K ℝ) :
    (A * B).rank = Fintype.card D ↔ Function.Injective A.mulVec ∧ Function.Surjective B.mulVec := by
  constructor
  · intro full
    have ha := Matrix.rank_mul_le_left A B
    have hb := Matrix.rank_mul_le_right A B
    rw [full] at ha hb
    exact ⟨(full_column_rank_iff A).mp (le_antisymm (Matrix.rank_le_card_width A) ha),
      (full_row_rank_iff B).mp (le_antisymm (by
        change Module.finrank ℝ (LinearMap.range B.mulVecLin) ≤ _
        rw [← Module.finrank_fintype_fun_eq_card ℝ (η := D)]
        simpa using (Submodule.finrank_mono (le_top : LinearMap.range B.mulVecLin ≤ ⊤))) hb)⟩
  · rintro ⟨ha, hb⟩
    have h := LinearMap.range_eq_top.mpr (show Function.Surjective B.mulVecLin from hb)
    rw [Matrix.rank, Matrix.mulVecLin_mul, LinearMap.range_comp, h, Submodule.map_top, ← Matrix.rank]
    exact (full_column_rank_iff A).mpr ha


noncomputable def rowFunctional [Fintype D] (v : D → ℝ) : (D → ℝ) →ₗ[ℝ] ℝ where
  toFun x := v ⬝ᵥ x
  map_add' x y := dotProduct_add v x y
  map_smul' t x := dotProduct_smul t v x

theorem linear_functional_has_dot_coordinates (f : (D → ℝ) →ₗ[ℝ] ℝ) :
    ∃ c : D → ℝ, f = rowFunctional c := by
  classical
  let coordinate (i : D) : D → ℝ := fun j => if j = i then 1 else 0
  refine ⟨fun i => f (coordinate i), LinearMap.ext ?_⟩
  intro x
  have basis_sum : (∑ i, x i • coordinate i) = x := by
    funext j
    simp [Finset.sum_apply, coordinate, smul_eq_mul, mul_ite, eq_comm]
  calc
    f x = f (∑ i, x i • coordinate i) := congrArg f basis_sum.symm
    _ = rowFunctional (fun i => f (coordinate i)) x := by
      simp [rowFunctional, dotProduct, smul_eq_mul, mul_comm]

/-- A scalar functional which vanishes on a surjective map's kernel factors through it. -/
theorem energy_factors_if_kernel_zero {X Y : Type*} [AddCommGroup X] [Module ℝ X]
    [AddCommGroup Y] [Module ℝ Y] (W : X →ₗ[ℝ] Y) (e : X →ₗ[ℝ] ℝ)
    (surj : Function.Surjective W) (zeroOnKernel : ∀ x, W x = 0 → e x = 0) :
    ∃ c : Y →ₗ[ℝ] ℝ, e = c.comp W := by
  classical
  let choose : Y → X := fun y => Classical.choose (surj y)
  have lifted (y : Y) : W (choose y) = y := Classical.choose_spec (surj y)
  have same {x y : X} (h : W x = W y) : e x = e y := by
    have hz := zeroOnKernel (x-y) (by simp [h])
    simpa only [map_sub, sub_eq_zero] using hz
  let c : Y →ₗ[ℝ] ℝ :=
    { toFun := fun y => e (choose y)
      map_add' := by
        intro x y
        change e (choose (x+y)) = e (choose x) + e (choose y)
        rw [← map_add]
        exact same (by simp [lifted])
      map_smul' := by
        intro t x
        change e (choose (t • x)) = t • e (choose x)
        rw [← map_smul]
        exact same (by simp [lifted]) }
  refine ⟨c, LinearMap.ext ?_⟩
  intro x
  change e x = e (choose (W x))
  exact same (lifted (W x)).symm

/-- Adding a single scalar row gives full image iff that row does not factor. -/
theorem augmented_map_surjective_iff {X Y : Type*} [AddCommGroup X] [Module ℝ X]
    [AddCommGroup Y] [Module ℝ Y] (W : X →ₗ[ℝ] Y) (e : X →ₗ[ℝ] ℝ) :
    Function.Surjective (W.prod e) ↔
      Function.Surjective W ∧ ¬ ∃ c : Y →ₗ[ℝ] ℝ, e = c.comp W := by
  constructor
  · intro h
    constructor
    · intro y
      obtain ⟨x, hx⟩ := h (y, 0)
      exact ⟨x, congrArg Prod.fst hx⟩
    · rintro ⟨c, hc⟩
      obtain ⟨x, hx⟩ := h (0, 1)
      have h0 : W x = 0 := congrArg Prod.fst hx
      have h1 : e x = 1 := congrArg Prod.snd hx
      rw [hc] at h1
      change c (W x) = 1 at h1
      rw [h0, map_zero] at h1
      norm_num at h1
  · rintro ⟨hs, hnot⟩
    have witness : ∃ x, W x = 0 ∧ e x ≠ 0 := by
      by_contra h
      push_neg at h
      exact hnot (energy_factors_if_kernel_zero W e hs h)
    obtain ⟨v, hv, ht⟩ := witness
    rintro ⟨y,z⟩
    obtain ⟨x,hx⟩ := hs y
    refine ⟨x + ((z-e x)/(e v)) • v, ?_⟩
    apply Prod.ext
    · simp [LinearMap.prod_apply, hx, hv]
    · change e (x + ((z-e x)/(e v)) • v) = z
      simp only [map_add, map_smul, smul_eq_mul]
      field_simp [ht]
      ring

theorem scalar_row_factors_iff [Fintype K] (W : Matrix D K ℝ) (e : K → ℝ) :
    (∃ c : (D → ℝ) →ₗ[ℝ] ℝ, rowFunctional e = c.comp W.mulVecLin) ↔
      ∃ coefficient : D → ℝ, ∀ j, e j = coefficient ⬝ᵥ W.col j := by
  classical
  constructor
  · rintro ⟨f,h⟩
    obtain ⟨c,hc⟩ := linear_functional_has_dot_coordinates f
    refine ⟨c, ?_⟩
    intro j
    have atj := DFunLike.congr_fun h (Pi.single j (1:ℝ))
    rw [LinearMap.comp_apply, Matrix.mulVecLin_apply, Matrix.mulVec_single_one, hc] at atj
    simpa [rowFunctional, dotProduct, Pi.single_apply, mul_ite, eq_comm] using atj
  · rintro ⟨c,h⟩
    refine ⟨rowFunctional c, LinearMap.ext ?_⟩
    intro x
    change e ⬝ᵥ x = c ⬝ᵥ W.mulVec x
    rw [Matrix.dotProduct_mulVec]
    have equal : e = Matrix.vecMul c W := funext h
    rw [equal]

theorem appended_row_full_iff [Fintype K] (W : Matrix D K ℝ) (e : K → ℝ) :
    Function.Surjective (appendRow W e).mulVec ↔
      Function.Surjective W.mulVec ∧ ¬ ∃ c : D → ℝ, ∀ j, e j = c ⬝ᵥ W.col j := by
  classical
  have result : Function.Surjective (appendRow W e).mulVec ↔
      Function.Surjective (W.mulVecLin.prod (rowFunctional e)) := by
    constructor
    · intro h
      rintro ⟨x,z⟩
      obtain ⟨v,hv⟩ := h (Sum.elim x (fun _ => z))
      refine ⟨v, Prod.ext (funext fun i => ?_) ?_⟩
      · exact congrFun hv (.inl i)
      · exact congrFun hv (.inr ())
    · intro h value
      obtain ⟨v,hv⟩ := h ((fun i => value (.inl i)),value (.inr ()))
      refine ⟨v, funext ?_⟩
      rintro (i|⟨⟩)
      · exact congrFun (congrArg Prod.fst hv) i
      · exact congrArg Prod.snd hv
  rw [result, augmented_map_surjective_iff, scalar_row_factors_iff]
  rfl

theorem sphere_condition_energy (M : Matrix D D ℝ) (hM : M.IsSymm)
    (k a c : D → ℝ) :
    energy M (k-c) = energy M (a-c) ↔ energy M k - energy M a = 2 * pair M c (k-a) := by
  have hpair : pair M c (k-a) = pair M k c - pair M a c := by
    calc
      pair M c (k-a) = pair M (k-a) c := metric_pair_comm M hM _ _
      _ = pair M k c - pair M a c := sub_dotProduct _ _ _
  rw [translated_energy M hM k c, translated_energy M hM a c, hpair]
  constructor
  · intro h
    linarith
  · intro h
    linarith

/-- Dependence of the augmented energy row is precisely an equal-metric-distance locus. -/
theorem weighted_energy_dependence_iff_sphere (M : Matrix D D ℝ) (hM : M.IsSymm)
    (k : K → D → ℝ) (anchor : D → ℝ) :
    (∃ coefficient : D → ℝ, ∀ j, -(energyDifference M k anchor j) / 2 =
      coefficient ⬝ᵥ (metricDifferences M k anchor).col j) ↔
      ∃ c : D → ℝ, ∀ j, energy M (k j-c) = energy M (anchor-c) := by
  constructor
  · rintro ⟨coefficient,h⟩
    refine ⟨-coefficient,fun j => (sphere_condition_energy M hM _ _ _).mpr ?_⟩
    have hj := h j
    change -(energy M (k j) - energy M anchor) / 2 =
      coefficient ⬝ᵥ M.mulVec (k j-anchor) at hj
    simp only [pair, neg_dotProduct]
    linarith
  · rintro ⟨c,h⟩
    refine ⟨-c,fun j => ?_⟩
    have hj := (sphere_condition_energy M hM (k j) anchor c).mp (h j)
    change -(energy M (k j) - energy M anchor) / 2 = (-c) ⬝ᵥ M.mulVec (k j-anchor)
    simp only [pair] at hj
    rw [neg_dotProduct]
    linarith

theorem metric_differences_surjective_iff [Fintype K] (M : Matrix D D ℝ) (hM : M.PosDef)
    (k : K → D → ℝ) (anchor : D → ℝ) :
    Function.Surjective (metricDifferences M k anchor).mulVec ↔
      Function.Surjective (differences k anchor).mulVec := by
  classical
  have hprod : metricDifferences M k anchor = M * differences k anchor := rfl
  rw [hprod]
  have hs := Matrix.mulVec_surjective_iff_isUnit.mpr hM.isUnit
  have hi := Matrix.mulVec_injective_of_isUnit hM.isUnit
  constructor
  · intro surj y
    obtain ⟨z,hz⟩ := surj (M.mulVec y)
    exact ⟨z,hi ((Matrix.mulVec_mulVec z M _).trans hz)⟩
  · intro surj y
    obtain ⟨x,hx⟩ := hs y
    obtain ⟨z,hz⟩ := surj x
    exact ⟨z,(Matrix.mulVec_mulVec z M _).symm.trans (by rw [hz,hx])⟩

/-- The full extra log-odds dimension on the fixed rectangle has three exact prerequisites. -/
theorem radial_full_extra_rank_iff [Fintype K] (M : Matrix D D ℝ) (hM : M.PosDef)
    (hSymm : M.IsSymm) (q : Q → D → ℝ) (k : K → D → ℝ) (anchor : D → ℝ) :
    (radialAnchored M q k anchor).rank = Fintype.card D + 1 ↔
      Function.Injective (liftedQueries q).mulVec ∧
      Function.Surjective (differences k anchor).mulVec ∧
      ¬ ∃ c : D → ℝ, ∀ j, energy M (k j-c) = energy M (anchor-c) := by
  have dim : Fintype.card (D ⊕ Unit) = Fintype.card D + 1 := by simp
  rw [radial_anchored_factor M hSymm, ← dim,
    maximal_rank_product_iff, appended_row_full_iff, metric_differences_surjective_iff M hM,
    weighted_energy_dependence_iff_sphere M hSymm]

/-- A compensated radial row with no additional terms always has this finite width bound. -/
theorem radial_rank_cap [Fintype K] (M : Matrix D D ℝ) (hM : M.IsSymm)
    (q : Q → D → ℝ) (k : K → D → ℝ) (anchor : D → ℝ) :
    (radialAnchored M q k anchor).rank ≤ Fintype.card D + 1 := by
  rw [radial_anchored_factor M hM]
  exact (Matrix.rank_mul_le_left _ _).trans (by simpa using
    (Matrix.rank_le_card_width (liftedQueries q)))

theorem positive_real_metric_is_symmetric (M : Matrix D D ℝ) (hM : M.PosDef) : M.IsSymm := by
  show M.transpose = M
  ext i j
  have h := congrArg (fun A : Matrix D D ℝ => A i j) hM.isHermitian.eq
  simpa [Matrix.conjTranspose_apply] using h

theorem metric_pair_transport (M : Matrix D D ℝ) (hM : M.IsSymm) (c x : D → ℝ) :
    pair M c x = M.mulVec c ⬝ᵥ x := by
  unfold pair
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hM]

theorem energy_in_unweighted_difference_rowspan_iff_sphere (M : Matrix D D ℝ) (hM : M.PosDef)
    (k : K → D → ℝ) (anchor : D → ℝ) :
    (∃ coefficient : D → ℝ, ∀ j, energyDifference M k anchor j =
      coefficient ⬝ᵥ (differences k anchor).col j) ↔
      ∃ c : D → ℝ, ∀ j, energy M (k j-c) = energy M (anchor-c) := by
  classical
  have hs := positive_real_metric_is_symmetric M hM
  constructor
  · rintro ⟨coefficient,h⟩
    have surj := Matrix.mulVec_surjective_iff_isUnit.mpr hM.isUnit
    obtain ⟨c,hc⟩ := surj ((1/2 : ℝ) • coefficient)
    refine ⟨c, fun j => (sphere_condition_energy M hs _ _ _).mpr ?_⟩
    have hj := h j
    change energy M (k j) - energy M anchor = coefficient ⬝ᵥ (k j-anchor) at hj
    rw [metric_pair_transport M hs, hc, smul_dotProduct, smul_eq_mul]
    linarith
  · rintro ⟨c,h⟩
    refine ⟨(2 : ℝ) • M.mulVec c, fun j => ?_⟩
    change energy M (k j) - energy M anchor = ((2 : ℝ) • M.mulVec c) ⬝ᵥ (k j-anchor)
    rw [smul_dotProduct, smul_eq_mul, ← metric_pair_transport M hs]
    exact (sphere_condition_energy M hs _ _ _).mp (h j)

theorem radial_full_rank_with_unweighted_rows [Fintype K] (M : Matrix D D ℝ) (hM : M.PosDef)
    (q : Q → D → ℝ) (k : K → D → ℝ) (anchor : D → ℝ) :
    (radialAnchored M q k anchor).rank = Fintype.card D + 1 ↔
      (liftedQueries q).rank = Fintype.card D + 1 ∧
      (differences k anchor).rank = Fintype.card D ∧
      ¬ ∃ c : D → ℝ, ∀ j, energyDifference M k anchor j = c ⬝ᵥ (differences k anchor).col j := by
  have dim : Fintype.card (D ⊕ Unit) = Fintype.card D + 1 := by simp
  rw [radial_full_extra_rank_iff M hM (positive_real_metric_is_symmetric M hM), ← dim,
    full_column_rank_iff, full_row_rank_iff, energy_in_unweighted_difference_rowspan_iff_sphere M hM]

theorem rank_unchanged_by_nonzero_scale [Fintype K] (A : Matrix Q K ℝ) {scale : ℝ}
    (hscale : scale ≠ 0) : (scale • A).rank = A.rank := by
  have ranges : LinearMap.range ((scale • A).mulVecLin) = LinearMap.range A.mulVecLin := by
    apply SetLike.ext
    intro z
    constructor
    · rintro ⟨v,h⟩
      refine ⟨scale • v,?_⟩
      change A.mulVec (scale • v) = z
      rw [Matrix.mulVec_smul, ← Matrix.smul_mulVec]
      exact h
    · rintro ⟨v,h⟩
      refine ⟨scale⁻¹ • v,?_⟩
      change (scale • A).mulVec (scale⁻¹ • v) = z
      rw [Matrix.smul_mulVec, Matrix.mulVec_smul, smul_smul, mul_inv_cancel₀ hscale, one_smul]
      exact h
  unfold Matrix.rank
  exact congrArg (fun S : Submodule ℝ (Q → ℝ) => Module.finrank ℝ S) ranges

noncomputable def correctedRadialLogOdds (M : Matrix D D ℝ) (q : Q → D → ℝ)
    (k : K → D → ℝ) (anchor : D → ℝ) (scale : ℝ) (bias : Q → K → ℝ)
    (anchorBias gauge partition : Q → ℝ) : Matrix Q K ℝ :=
  Matrix.of fun i j =>
    Real.log (Real.exp (scale * radial M (q i) (k j) + bias i j + gauge i) / partition i) -
    Real.log (Real.exp (scale * radial M (q i) anchor + anchorBias i + gauge i) / partition i) -
    (bias i j - anchorBias i)

theorem corrected_log_odds_have_radial_rank [Fintype K] (M : Matrix D D ℝ)
    (q : Q → D → ℝ) (k : K → D → ℝ) (anchor : D → ℝ) {scale : ℝ} (hScale : 0 < scale)
    (bias : Q → K → ℝ) (anchorBias gauge partition : Q → ℝ)
    (positive : ∀ i, 0 < partition i) :
    (correctedRadialLogOdds M q k anchor scale bias anchorBias gauge partition).rank =
      (radialAnchored M q k anchor).rank := by
  have equal : correctedRadialLogOdds M q k anchor scale bias anchorBias gauge partition =
      scale • radialAnchored M q k anchor := by
    ext i j
    change Real.log (Real.exp _ / partition i) - Real.log (Real.exp _ / partition i) - _ =
      scale * (radial M (q i) (k j) - radial M (q i) anchor)
    rw [Real.log_div (Real.exp_ne_zero _) (ne_of_gt (positive i)),
      Real.log_div (Real.exp_ne_zero _) (ne_of_gt (positive i)), Real.log_exp, Real.log_exp]
    ring
  rw [equal, rank_unchanged_by_nonzero_scale _ (ne_of_gt hScale)]

/-- The unit-circle anisotropy witness. Anchor is the first key. -/
noncomputable def witnessMetric : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.diagonal ![1, 2]

noncomputable def witnessQueries : Fin 3 → Fin 2 → ℝ :=
  ![![1, 0], ![-1, 0], ![0, 1]]

noncomputable def witnessOtherKeys : Fin 3 → Fin 2 → ℝ :=
  ![![-1, 0], ![0, 1], ![0, -1]]

noncomputable def witnessAllKeys : Fin 4 → Fin 2 → ℝ :=
  ![![1, 0], ![-1, 0], ![0, 1], ![0, -1]]

noncomputable def witnessScores : Matrix (Fin 3) (Fin 3) ℝ :=
  radialAnchored witnessMetric witnessQueries witnessOtherKeys ![1, 0]

theorem witness_metric_positive : witnessMetric.PosDef := by
  constructor
  · show witnessMetric.conjTranspose = witnessMetric
    ext i j
    fin_cases i <;> fin_cases j <;>
      norm_num [witnessMetric, Matrix.conjTranspose_apply, Matrix.diagonal_apply]
  · intro x hx
    have hn : x 0 ≠ 0 ∨ x 1 ≠ 0 := by
      obtain ⟨i, hi⟩ := Function.ne_iff.mp hx
      fin_cases i
      · exact Or.inl hi
      · exact Or.inr hi
    simp [witnessMetric, Matrix.mulVec, dotProduct, Fin.sum_univ_two, Matrix.diagonal_apply]
    rcases hn with h | h
    · nlinarith [sq_pos_of_ne_zero h, sq_nonneg (x 1)]
    · nlinarith [sq_nonneg (x 0), sq_pos_of_ne_zero h]

theorem witness_keys_are_euclidean_unit (i : Fin 4) :
    witnessAllKeys i ⬝ᵥ witnessAllKeys i = 1 := by
  fin_cases i <;> norm_num [witnessAllKeys, dotProduct, Fin.sum_univ_two]

theorem witness_anchored_table :
    witnessScores = !![-2, -(3/2), -(3/2); 2, 1/2, 1/2; 0, 3/2, -(5/2)] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [witnessScores, radialAnchored, radial, energy, pair, witnessQueries, witnessOtherKeys,
      witnessMetric, dotProduct, Matrix.mulVec, Fin.sum_univ_two, Matrix.diagonal_apply]

theorem witness_anchored_det : witnessScores.det = -8 := by
  rw [witness_anchored_table, Matrix.det_fin_three]
  change (-2 : ℝ) * (1/2) * (-(5/2)) - (-2) * (1/2) * (3/2) -
    (-(3/2)) * 2 * (-(5/2)) + (-(3/2)) * (1/2) * 0 +
    (-(3/2)) * 2 * (3/2) - (-(3/2)) * (1/2) * 0 = -8
  norm_num

theorem witness_requires_three_dot_coordinates : witnessScores.rank = 3 := by
  have hdet : IsUnit witnessScores.det := isUnit_iff_ne_zero.mpr (by rw [witness_anchored_det]; norm_num)
  have hmat := (Matrix.isUnit_iff_isUnit_det witnessScores).mpr hdet
  have hr := (full_column_rank_iff witnessScores).mpr (Matrix.mulVec_injective_of_isUnit hmat)
  simpa using hr

theorem witness_dot_preserves_every_order_and_tie (r : Fin 3) (i j : Fin 4) :
    pair witnessMetric (witnessQueries r) (witnessAllKeys i) ≤
      pair witnessMetric (witnessQueries r) (witnessAllKeys j) ↔
    radial witnessMetric (witnessQueries r) (witnessAllKeys i) ≤
      radial witnessMetric (witnessQueries r) (witnessAllKeys j) := by
  fin_cases r <;> fin_cases i <;> fin_cases j <;>
    norm_num [radial, energy, pair, witnessQueries, witnessAllKeys, witnessMetric, dotProduct,
      Matrix.mulVec, Fin.sum_univ_two, Matrix.diagonal_apply]

theorem corrected_log_odds_full_rank_iff [Fintype K] (M : Matrix D D ℝ) (hM : M.PosDef)
    (q : Q → D → ℝ) (k : K → D → ℝ) (anchor : D → ℝ) {scale : ℝ} (hScale : 0 < scale)
    (bias : Q → K → ℝ) (anchorBias gauge partition : Q → ℝ)
    (positive : ∀ i, 0 < partition i) :
    (correctedRadialLogOdds M q k anchor scale bias anchorBias gauge partition).rank =
      Fintype.card D + 1 ↔
      (liftedQueries q).rank = Fintype.card D + 1 ∧
      (differences k anchor).rank = Fintype.card D ∧
      ¬ ∃ c : D → ℝ, ∀ j, energy M (k j-c) = energy M (anchor-c) := by
  rw [corrected_log_odds_have_radial_rank M q k anchor hScale bias anchorBias gauge partition positive,
    radial_full_rank_with_unweighted_rows M hM, energy_in_unweighted_difference_rowspan_iff_sphere M hM]

/-- Even arbitrary re-embedding in two dimensions cannot match these anchored log odds. -/
theorem witness_no_width_two_dot_factorization
    (A : Matrix (Fin 3) (Fin 2) ℝ) (B : Matrix (Fin 2) (Fin 3) ℝ) :
    A * B ≠ witnessScores := by
  intro equal
  have cap := (Matrix.rank_mul_le_left A B).trans (Matrix.rank_le_card_width A)
  rw [equal, witness_requires_three_dot_coordinates] at cap
  simp at cap

theorem witness_has_no_common_metric_sphere :
    ¬ ∃ c : Fin 2 → ℝ, ∀ j, energy witnessMetric (witnessOtherKeys j-c) =
      energy witnessMetric (![1, 0]-c) := by
  have result := (radial_full_extra_rank_iff witnessMetric witness_metric_positive
    (positive_real_metric_is_symmetric witnessMetric witness_metric_positive)
    witnessQueries witnessOtherKeys ![1, 0]).mp (by
      change witnessScores.rank = _
      rw [witness_requires_three_dot_coordinates]
      norm_num)
  exact result.2.2

end KAM.RadialWidth
