import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
### Attention geometry and controls from the KAM research plan

All computations are exact. The finite set is the common unmasked key set for one row.
The metric is diagonal in these statements, as in the legacy radial score implementation.
-/

namespace KAM.AttentionGeometry

noncomputable def dot {D : Type*} [Fintype D] (metric q k : D → ℝ) : ℝ :=
  ∑ d, metric d * q d * k d

noncomputable def normSq {D : Type*} [Fintype D] (metric q : D → ℝ) : ℝ :=
  dot metric q q

noncomputable def distSq {D : Type*} [Fintype D] (metric q k : D → ℝ) : ℝ :=
  ∑ d, metric d * (q d - k d) ^ 2

noncomputable def radial {D : Type*} [Fintype D] (metric q k : D → ℝ) (τ : ℝ) : ℝ :=
  -distSq metric q k / (2 * τ)

noncomputable def rowWeight {I : Type*} (keys : Finset I) (s : I → ℝ) (key : I) : ℝ :=
  Real.exp (s key) / ∑ i ∈ keys, Real.exp (s i)

theorem distance_expansion {D : Type*} [Fintype D] (metric q k : D → ℝ) :
    distSq metric q k = normSq metric q - 2 * dot metric q k + normSq metric k := by
  simp only [distSq, normSq, dot, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro d _
  ring

/-- The direct radial score differs from the key-energy-corrected bilinear form by a row constant. -/
theorem radial_expansion {D : Type*} [Fintype D] (metric q k : D → ℝ) {τ : ℝ} (nonzero : τ ≠ 0) :
    radial metric q k τ = dot metric q k / τ - normSq metric k / (2 * τ) - normSq metric q / (2 * τ) := by
  unfold radial
  rw [distance_expansion]
  field_simp [nonzero]
  ring

/-- Adding a common row constant leaves all weights unchanged. -/
theorem row_shift_invariant {I : Type*} (keys : Finset I) (nonempty : keys.Nonempty) (s : I → ℝ)
    (key : I) (c : ℝ) : rowWeight keys (fun i => c + s i) key = rowWeight keys s key := by
  unfold rowWeight
  simp only [Real.exp_add, ← Finset.mul_sum]
  have h := Finset.sum_pos (fun i _ => Real.exp_pos (s i)) nonempty
  field_simp [(Real.exp_pos c).ne', h.ne']

/-- Correcting every radial score by its key energy gives the same row weights as dot. -/
theorem corrected_radial_matches_dot {D I : Type*} [Fintype D] (metric q : D → ℝ) (k : I → D → ℝ)
    (keys : Finset I) (nonempty : keys.Nonempty) (key : I) {τ : ℝ} (nonzero : τ ≠ 0) (bias : I → ℝ) :
    rowWeight keys (fun j => radial metric q (k j) τ + normSq metric (k j) / (2 * τ) + bias j) key =
      rowWeight keys (fun j => dot metric q (k j) / τ + bias j) key := by
  have same : (fun j => radial metric q (k j) τ + normSq metric (k j) / (2 * τ) + bias j) =
      fun j => -normSq metric q / (2 * τ) + (dot metric q (k j) / τ + bias j) := by
    funext j
    rw [radial_expansion metric q (k j) nonzero]
    ring
  rw [same, row_shift_invariant keys nonempty]

/-- Fixed key energy is sufficient for the uncorrected radial score to match weighted dot. -/
theorem constant_energy_radial_matches_dot {D I : Type*} [Fintype D] (metric q : D → ℝ) (k : I → D → ℝ)
    (keys : Finset I) (nonempty : keys.Nonempty) (key : I) {τ : ℝ} (nonzero : τ ≠ 0)
    (e : ℝ) (constant : ∀ j, normSq metric (k j) = e) (bias : I → ℝ) :
    rowWeight keys (fun j => radial metric q (k j) τ + bias j) key =
      rowWeight keys (fun j => dot metric q (k j) / τ + bias j) key := by
  have same : (fun j => radial metric q (k j) τ + bias j) =
      fun j => -(e + normSq metric q) / (2 * τ) + (dot metric q (k j) / τ + bias j) := by
    funext j
    rw [radial_expansion metric q (k j) nonzero, constant]
    ring
  rw [same, row_shift_invariant keys nonempty]

/-- Exact unit Euclidean keys give spherical dot with inverse temperature one over bandwidth squared. -/
theorem spherical_radial_matches_dot {D I : Type*} [Fintype D] (q : D → ℝ) (k : I → D → ℝ)
    (keys : Finset I) (nonempty : keys.Nonempty) (key : I) {σ : ℝ} (bandwidth : σ ≠ 0)
    (unit : ∀ j, normSq (fun _ => 1) (k j) = 1) (bias : I → ℝ) :
    rowWeight keys (fun j => radial (fun _ => 1) q (k j) (σ ^ 2) + bias j) key =
      rowWeight keys (fun j => dot (fun _ => 1) q (k j) / σ ^ 2 + bias j) key := by
  exact constant_energy_radial_matches_dot _ q k keys nonempty key (pow_ne_zero _ bandwidth) 1 unit bias

/-- Normalizing Euclidean keys does not make their anisotropic energies equal. -/
theorem unit_keys_can_have_different_metric_energy :
    ∃ metric a b : Fin 2 → ℝ, (∀ i, 0 < metric i) ∧ normSq (fun _ => 1) a = 1 ∧
      normSq (fun _ => 1) b = 1 ∧ normSq metric a ≠ normSq metric b := by
  refine ⟨![1, 2], ![1, 0], ![0, 1], ?_, ?_, ?_, ?_⟩
  · intro i
    fin_cases i <;> norm_num
  all_goals norm_num [normSq, dot, Fin.sum_univ_two]

/-- Positive row scaling and a shared bias preserve strict score order. -/
theorem positive_row_scale_order (left right β shift : ℝ) (positive : 0 < β) :
    β * left + shift < β * right + shift ↔ left < right := by
  rw [add_lt_add_iff_right]
  constructor
  · intro h
    by_contra! opposite
    exact (not_le_of_gt h) (mul_le_mul_of_nonneg_left opposite positive.le)
  · intro h
    exact mul_lt_mul_of_pos_left h positive

/-- Scaling individual keys to unit length can reverse a ranking. -/
theorem key_normalization_can_reverse_order :
    ∃ q a b : Fin 2 → ℝ, ∃ an bn : ℝ, 0 < an ∧ 0 < bn ∧
      normSq (fun _ => 1) a = an ^ 2 ∧ normSq (fun _ => 1) b = bn ^ 2 ∧
      dot (fun _ => 1) q b < dot (fun _ => 1) q a ∧
      dot (fun _ => 1) q a / an < dot (fun _ => 1) q b / bn := by
  refine ⟨![1, 0], ![3, 4], ![2, 0], 5, 2, ?_⟩
  norm_num [normSq, dot, Fin.sum_univ_two]

/-- On a common allowed set the softmax normalizer cancels from log odds. -/
theorem row_log_odds {I : Type*} (keys : Finset I) (nonempty : keys.Nonempty)
    (s : I → ℝ) (alt reference : I) :
    Real.log (rowWeight keys s alt / rowWeight keys s reference) = s alt - s reference := by
  let z := ∑ i ∈ keys, Real.exp (s i)
  have nz : z ≠ 0 := (Finset.sum_pos (fun i _ => Real.exp_pos (s i)) nonempty).ne'
  unfold rowWeight
  change Real.log ((Real.exp (s alt) / z) / (Real.exp (s reference) / z)) = _
  have eq : (Real.exp (s alt) / z) / (Real.exp (s reference) / z) = Real.exp (s alt) / Real.exp (s reference) := by
    field_simp [nz, (Real.exp_pos (s reference)).ne']
  rw [eq, ← Real.exp_sub, Real.log_exp]

/-- A bounded logit range bounds the highest attainable weighted probability at fixed candidate count. -/
theorem bounded_logits_weight {I : Type*} [DecidableEq I] (keys : Finset I) (s : I → ℝ) (key : I)
    (valid : key ∈ keys) (lo hi : ℝ) (range : ∀ i ∈ keys, lo ≤ s i ∧ s i ≤ hi) :
    rowWeight keys s key ≤ Real.exp hi / (Real.exp hi + ((keys.erase key).card : ℝ) * Real.exp lo) := by
  have hz := Finset.sum_pos (fun i _ => Real.exp_pos (s i)) ⟨key, valid⟩
  have hother : ((keys.erase key).card : ℝ) * Real.exp lo ≤ ∑ i ∈ keys.erase key, Real.exp (s i) := by
    rw [← nsmul_eq_mul, ← Finset.sum_const]
    exact Finset.sum_le_sum (fun i h => Real.exp_le_exp.mpr (range i (Finset.mem_of_mem_erase h)).1)
  have ha := Real.exp_le_exp.mpr (range key valid).2
  have hcount : 0 ≤ ((keys.erase key).card : ℝ) * Real.exp lo := by positivity
  have hright : 0 < Real.exp hi + ((keys.erase key).card : ℝ) * Real.exp lo := by positivity
  unfold rowWeight
  apply (div_le_div_iff₀ hz hright).mpr
  rw [← Finset.sum_erase_add _ _ valid]
  nlinarith [mul_le_mul_of_nonneg_right ha hcount, mul_le_mul_of_nonneg_left hother (Real.exp_pos hi).le]

/-- The concentration bound is attained by a high logit and uniformly low alternatives. -/
theorem bounded_logits_sharp {I : Type*} [DecidableEq I] (keys : Finset I) (key : I)
    (valid : key ∈ keys) (lo hi : ℝ) :
    rowWeight keys (fun i => if i = key then hi else lo) key =
      Real.exp hi / (Real.exp hi + ((keys.erase key).card : ℝ) * Real.exp lo) := by
  unfold rowWeight
  rw [← Finset.sum_erase_add _ _ valid]
  change Real.exp (if key = key then hi else lo) /
    ((∑ i ∈ keys.erase key, Real.exp (if i = key then hi else lo)) + Real.exp (if key = key then hi else lo)) = _
  rw [if_pos rfl, add_comm]
  apply congrArg (fun x : ℝ => Real.exp hi / (Real.exp hi + x))
  calc
    ∑ i ∈ keys.erase key, Real.exp (if i = key then hi else lo) = ∑ _i ∈ keys.erase key, Real.exp lo := by
      exact Finset.sum_congr rfl (fun i h => by rw [if_neg (Finset.ne_of_mem_erase h)])
    _ = _ := by simp [nsmul_eq_mul]

/-- The unmasked logit matrix factors through the head width, regardless of the feature map. -/
theorem factorized_logits_rank {Q K : Type*} [Fintype Q] [Fintype K] {width : ℕ}
    (query : Matrix Q (Fin width) ℝ) (key : Matrix (Fin width) K ℝ) :
    (query * key).rank ≤ width :=
  (Matrix.rank_mul_le_left query key).trans ((Matrix.rank_le_card_width query).trans (Fintype.card_fin width).le)

/-- The matrix rank is attainable as the feature width, using coordinates of its columns. -/
theorem exact_rank_factorization {Q K : Type*} [Fintype Q] [Fintype K]
    (scores : Matrix Q K ℝ) :
    ∃ query : Matrix Q (Fin scores.rank) ℝ, ∃ key : Matrix (Fin scores.rank) K ℝ,
      query * key = scores := by
  classical
  let image := LinearMap.range scores.mulVecLin
  let basis : Module.Basis (Fin scores.rank) ℝ image := Module.finBasis ℝ image
  let col (j : K) : image := ⟨scores.col j, by
    use Pi.single j 1
    simp only [Matrix.mulVecLin_apply, Matrix.mulVec_single_one]⟩
  let query : Matrix Q (Fin scores.rank) ℝ := Matrix.of (fun i d => (basis d).val i)
  let key : Matrix (Fin scores.rank) K ℝ := Matrix.of (fun d j => basis.repr (col j) d)
  refine ⟨query, key, ?_⟩
  ext i j
  have h := congrArg (fun x : image => x.val i) (basis.sum_repr (col j))
  simpa only [query, key, Matrix.mul_apply, Matrix.of_apply, Submodule.coe_sum, Finset.sum_apply,
    Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, mul_comm, col, Matrix.col_apply] using h

/-- Common-mask, bias-free softmax log odds retain the same factorization and rank ceiling. -/
theorem factorized_log_odds_rank {Q K : Type*} [Fintype Q] [Fintype K] {width : ℕ}
    (query : Matrix Q (Fin width) ℝ) (key : Matrix (Fin width) K ℝ)
    (keys : Finset K) (nonempty : keys.Nonempty) (reference : ↑keys) :
    (Matrix.of fun i (j : ↑keys) => Real.log (rowWeight keys ((query * key) i) j.val /
      rowWeight keys ((query * key) i) reference.val)).rank ≤ width := by
  let differences : Matrix (Fin width) ↑keys ℝ := Matrix.of fun d j => key d j.val - key d reference.val
  have h : (Matrix.of fun i (j : ↑keys) => Real.log (rowWeight keys ((query * key) i) j.val /
      rowWeight keys ((query * key) i) reference.val)) = query * differences := by
    ext i j
    change Real.log (rowWeight keys ((query * key) i) j.val / rowWeight keys ((query * key) i) reference.val) = _
    rw [row_log_odds keys nonempty]
    simp only [differences, Matrix.mul_apply, Matrix.of_apply, mul_sub, Finset.sum_sub_distrib]
  rw [h]
  exact factorized_logits_rank query differences

noncomputable def logOdds {Q K : Type*} (probability : Matrix Q K ℝ) (reference : K) : Matrix Q K ℝ :=
  Matrix.of fun i j => Real.log (probability i j / probability i reference)

/-- Log odds of a strictly positive normalized row recover that row under softmax. -/
theorem log_odds_recover_probability {Q K : Type*} [Fintype K] (probability : Matrix Q K ℝ)
    (reference : K) (positive : ∀ i j, 0 < probability i j)
    (normalized : ∀ i, ∑ j, probability i j = 1) (i : Q) (j : K) :
    rowWeight Finset.univ (logOdds probability reference i) j = probability i j := by
  have expRatio (k : K) : Real.exp (logOdds probability reference i k) =
      probability i k / probability i reference := Real.exp_log (div_pos (positive i k) (positive i reference))
  have denominator : (∑ k, probability i k / probability i reference) = 1 / probability i reference := by
    simp only [div_eq_mul_inv, ← Finset.sum_mul, normalized]
  simp only [rowWeight, expRatio, denominator]
  field_simp [(positive i reference).ne']

/-- Free query and key embeddings realize a positive distribution at its log-odds rank. -/
theorem log_odds_rank_is_attainable {Q K : Type*} [Fintype Q] [Fintype K]
    (probability : Matrix Q K ℝ) (reference : K)
    (positive : ∀ i j, 0 < probability i j) (normalized : ∀ i, ∑ j, probability i j = 1) :
    ∃ query : Matrix Q (Fin (logOdds probability reference).rank) ℝ,
      ∃ key : Matrix (Fin (logOdds probability reference).rank) K ℝ,
        ∀ i j, rowWeight Finset.univ ((query * key) i) j = probability i j := by
  obtain ⟨query, key, h⟩ := exact_rank_factorization (logOdds probability reference)
  refine ⟨query, key, ?_⟩
  rw [h]
  exact log_odds_recover_probability probability reference positive normalized

/-- Every factorization producing these row probabilities has width at least the log-odds rank. -/
theorem log_odds_rank_is_necessary {Q K : Type*} [Fintype Q] [Fintype K] {width : ℕ}
    (probability : Matrix Q K ℝ) (reference : K)
    (query : Matrix Q (Fin width) ℝ) (key : Matrix (Fin width) K ℝ)
    (produces : ∀ i j, rowWeight Finset.univ ((query * key) i) j = probability i j) :
    (logOdds probability reference).rank ≤ width := by
  classical
  let differences : Matrix (Fin width) K ℝ := Matrix.of fun d j => key d j - key d reference
  have h : logOdds probability reference = query * differences := by
    ext i j
    simp only [logOdds, Matrix.of_apply, ← produces, row_log_odds Finset.univ ⟨reference, Finset.mem_univ _⟩,
      differences, Matrix.mul_apply, Matrix.of_apply, mul_sub, Finset.sum_sub_distrib]
  rw [h]
  exact factorized_logits_rank query differences

/-- The minimum feasible width is independent of which key centers the odds. -/
theorem log_odds_rank_reference_invariant {Q K : Type*} [Fintype Q] [Fintype K]
    (probability : Matrix Q K ℝ) (a b : K) (positive : ∀ i j, 0 < probability i j)
    (normalized : ∀ i, ∑ j, probability i j = 1) :
    (logOdds probability a).rank = (logOdds probability b).rank := by
  obtain ⟨qa, ka, producedA⟩ := log_odds_rank_is_attainable probability a positive normalized
  obtain ⟨qb, kb, producedB⟩ := log_odds_rank_is_attainable probability b positive normalized
  exact le_antisymm (log_odds_rank_is_necessary probability a qb kb producedB)
    (log_odds_rank_is_necessary probability b qa ka producedA)

/-- Row softmax can turn a width-one factorization into a full-rank two-by-two matrix. -/
theorem softmax_can_raise_rank :
    ∃ s : Matrix (Fin 2) (Fin 2) ℝ, s.rank ≤ 1 ∧
      (Matrix.of fun i j => rowWeight Finset.univ (s i) j).rank = 2 := by
  let q : Matrix (Fin 2) (Fin 1) ℝ := Matrix.of (fun i _ => i.val)
  let k : Matrix (Fin 1) (Fin 2) ℝ := Matrix.of (fun _ j => j.val)
  let s := q * k
  let p : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of (fun i j => rowWeight Finset.univ (s i) j)
  refine ⟨s, factorized_logits_rank q k, ?_⟩
  change p.rank = 2
  suffices nz : p.det ≠ 0 by
    simpa using p.rank_of_isUnit ((p.isUnit_iff_isUnit_det).mpr (isUnit_iff_ne_zero.mpr nz))
  rw [Matrix.det_fin_two]
  have ep : 1 < Real.exp 1 := Real.one_lt_exp_iff.mpr (by norm_num)
  have pe : 0 < 1 + Real.exp 1 := by positivity
  norm_num [p, rowWeight, s, q, k, Matrix.mul_apply, Fin.sum_univ_two, Fin.sum_univ_one, Real.exp_zero]
  field_simp [pe.ne']
  linarith

end KAM.AttentionGeometry
