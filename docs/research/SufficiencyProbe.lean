import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
### Ridge-logistic evidence scoring

Each native label is folded into a signed feature vector. A paired example has
feature vector (removed − sham, 0); the final coordinate is the intercept.
The theorems refer to the real-valued fitted score, before floating-point export.
-/

namespace KAM.SufficiencyProbe

open scoped BigOperators InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def logisticSlope (z : ℝ) : ℝ :=
  -(1 / (1 + Real.exp z))

theorem logistic_slope_monotone : Monotone logisticSlope := by
  intro a b hab
  have exp_order := Real.exp_le_exp.mpr hab
  have positive : 0 < 1 + Real.exp a := by linarith [Real.exp_pos a]
  have denom_order : 1 + Real.exp a ≤ 1 + Real.exp b := by linarith
  exact neg_le_neg (one_div_le_one_div_of_le positive denom_order)

/-- The intercept and any common additive feature shift cancel in a pair. -/
theorem affine_pair_invariant (w removed sham shift : E) (bias : ℝ) :
    (⟪w, removed + shift⟫_ℝ + bias) - (⟪w, sham + shift⟫_ℝ + bias) =
      ⟪w, removed - sham⟫_ℝ := by
  simp only [inner_add_right, inner_sub_right]
  ring

/-- The two marginal effects of a symmetric state exchange sum to the original paired difference. -/
theorem crossed_state_decomposition (rr rs sr ss : ℝ) :
    ((rr - rs) + (sr - ss)) / 2 + ((rr - sr) + (rs - ss)) / 2 = rr - ss := by
  ring

/-- If each crossed read is close to its donor, the average residual host effect is small. -/
theorem crossed_host_effect_bound (rr rs sr ss er es : ℝ)
    (first : |rr - sr| ≤ er) (second : |rs - ss| ≤ es) :
    |((rr - sr) + (rs - ss)) / 2| ≤ (er + es) / 2 := by
  rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  apply div_le_div_of_nonneg_right _ (by norm_num)
  exact (abs_add_le _ _).trans (add_le_add first second)

/-- A kernel between signed pairs needs only four evaluations of the point kernel. -/
theorem signed_kernel_expansion (removed sham fitRemoved fitSham : E) :
    ⟪removed - sham, fitRemoved - fitSham⟫_ℝ =
      ⟪removed, fitRemoved⟫_ℝ - ⟪removed, fitSham⟫_ℝ -
        ⟪sham, fitRemoved⟫_ℝ + ⟪sham, fitSham⟫_ℝ := by
  simp only [inner_sub_left, inner_sub_right]
  ring

/-- The four squared distances cancel the point norms and recover the signed inner product. -/
theorem signed_squared_distance_cancellation (removed sham fitRemoved fitSham : E) :
    ‖removed - fitRemoved‖ ^ 2 - ‖removed - fitSham‖ ^ 2 -
      ‖sham - fitRemoved‖ ^ 2 + ‖sham - fitSham‖ ^ 2 =
        -2 * ⟪removed - sham, fitRemoved - fitSham⟫_ℝ := by
  simp only [norm_sub_sq_real, signed_kernel_expansion]
  ring

/-- The Gram matrix of signed pairs is positive semidefinite for any inner product feature space. -/
theorem signed_kernel_gram_nonneg {I : Type*} (samples : Finset I)
    (removed sham : I → E) (weight : I → ℝ) :
    0 ≤ ∑ i ∈ samples, ∑ j ∈ samples,
      weight i * weight j * ⟪removed i - sham i, removed j - sham j⟫_ℝ := by
  let v : E := ∑ i ∈ samples, weight i • (removed i - sham i)
  calc
    0 ≤ ⟪v, v⟫_ℝ := real_inner_self_nonneg
    _ = _ := by
      unfold v
      rw [sum_inner]
      apply Finset.sum_congr rfl
      intro i _
      rw [real_inner_smul_left, inner_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      rw [real_inner_smul_right, mul_assoc]

/-- A fitted combination of signed pairs gives a point score difference by kernel evaluation. -/
theorem signed_kernel_prediction {I : Type*} (samples : Finset I)
    (removed sham : I → E) (coef : I → ℝ) (a b : E) :
    ⟪∑ i ∈ samples, coef i • (removed i - sham i), a - b⟫_ℝ =
      ∑ i ∈ samples, coef i * (⟪removed i, a⟫_ℝ - ⟪removed i, b⟫_ℝ -
        ⟪sham i, a⟫_ℝ + ⟪sham i, b⟫_ℝ) := by
  simp only [sum_inner, real_inner_smul_left, signed_kernel_expansion]

noncomputable def gradient {ι : Type*} (examples : Finset ι)
    (signedFeature : ι → E) (weight : ι → ℝ) (ridge : ℝ) (θ : E) : E :=
  (∑ i ∈ examples, (weight i * logisticSlope ⟪θ, signedFeature i⟫_ℝ) • signedFeature i)
    + ridge • θ

/-- Every nonnegative-weight logistic term contributes a nonnegative part to
the gradient difference along the parameter displacement. -/
theorem logistic_gradient_contribution_nonneg (a b v : E) (weight : ℝ)
    (hweight : 0 ≤ weight) :
    0 ≤ ⟪(weight * logisticSlope ⟪a, v⟫_ℝ) • v -
          (weight * logisticSlope ⟪b, v⟫_ℝ) • v, a - b⟫_ℝ := by
  simp only [inner_sub_left, real_inner_smul_left, inner_sub_right]
  let x : ℝ := ⟪a, v⟫_ℝ
  let y : ℝ := ⟪b, v⟫_ℝ
  have xa : ⟪v, a⟫_ℝ = x := real_inner_comm a v
  have yb : ⟪v, b⟫_ℝ = y := real_inner_comm b v
  rw [xa, yb]
  change 0 ≤ weight * logisticSlope x * x - weight * logisticSlope y * x -
    (weight * logisticSlope x * y - weight * logisticSlope y * y)
  have product : 0 ≤ (logisticSlope x - logisticSlope y) * (x - y) := by
    rcases le_total x y with order | order
    · exact mul_nonneg_of_nonpos_of_nonpos
        (sub_nonpos.mpr (logistic_slope_monotone order)) (sub_nonpos.mpr order)
    · exact mul_nonneg (sub_nonneg.mpr (logistic_slope_monotone order)) (sub_nonneg.mpr order)
  calc
    0 ≤ weight * ((logisticSlope x - logisticSlope y) * (x - y)) := mul_nonneg hweight product
    _ = _ := by ring

theorem ridge_logistic_gradient_strongly_monotone {ι : Type*} (examples : Finset ι)
    (signedFeature : ι → E) (weight : ι → ℝ) (ridge : ℝ) (a b : E)
    (hweight : ∀ i ∈ examples, 0 ≤ weight i) :
    ridge * ‖a - b‖ ^ 2 ≤
      ⟪gradient examples signedFeature weight ridge a -
        gradient examples signedFeature weight ridge b, a - b⟫_ℝ := by
  let f := fun t : E => fun i => (weight i * logisticSlope ⟪t, signedFeature i⟫_ℝ) • signedFeature i
  have dataTerm : 0 ≤ ∑ i ∈ examples, ⟪f a i - f b i, a - b⟫_ℝ :=
    Finset.sum_nonneg fun i hi => logistic_gradient_contribution_nonneg a b (signedFeature i) (weight i) (hweight i hi)
  change _ ≤ ⟪((∑ i ∈ examples, f a i) + ridge • a) -
    ((∑ i ∈ examples, f b i) + ridge • b), a - b⟫_ℝ
  have arrange : ((∑ i ∈ examples, f a i) + ridge • a) -
      ((∑ i ∈ examples, f b i) + ridge • b) =
      (∑ i ∈ examples, (f a i - f b i)) + ridge • (a - b) := by
    rw [Finset.sum_sub_distrib, smul_sub]
    abel
  rw [arrange, inner_add_left, sum_inner, real_inner_smul_left, real_inner_self_eq_norm_sq]
  exact le_add_of_nonneg_left dataTerm

/-- The optimizer's gradient residual gives a distance certificate against a
stationary point of the real-valued ridge-logistic problem. -/
theorem gradient_residual_bounds_parameter_error {ι : Type*} (examples : Finset ι)
    (signedFeature : ι → E) (weight : ι → ℝ) (ridge : ℝ) (candidate optimum : E)
    (hweight : ∀ i ∈ examples, 0 ≤ weight i) (positive : 0 < ridge)
    (stationary : gradient examples signedFeature weight ridge optimum = 0) :
    ‖candidate - optimum‖ ≤ ‖gradient examples signedFeature weight ridge candidate‖ / ridge := by
  have bounded := ridge_logistic_gradient_strongly_monotone examples signedFeature weight ridge
    candidate optimum hweight
  rw [stationary, sub_zero] at bounded
  have cs := real_inner_le_norm (gradient examples signedFeature weight ridge candidate) (candidate - optimum)
  by_cases h : ‖candidate - optimum‖ = 0
  · rw [h]
    exact div_nonneg (norm_nonneg _) positive.le
  have distance : 0 < ‖candidate - optimum‖ :=
    lt_of_le_of_ne (norm_nonneg _) (Ne.symm h)
  apply (le_div_iff₀ positive).mpr
  have cancel : ‖candidate - optimum‖ * ridge * ‖candidate - optimum‖ ≤
      ‖gradient examples signedFeature weight ridge candidate‖ * ‖candidate - optimum‖ := by
    calc
      _ = ridge * ‖candidate - optimum‖ ^ 2 := by ring
      _ ≤ _ := bounded.trans cs
  exact le_of_mul_le_mul_right cancel distance

theorem stationary_point_unique {ι : Type*} (examples : Finset ι)
    (signedFeature : ι → E) (weight : ι → ℝ) (ridge : ℝ) (a b : E)
    (hweight : ∀ i ∈ examples, 0 ≤ weight i) (positive : 0 < ridge)
    (ha : gradient examples signedFeature weight ridge a = 0)
    (hb : gradient examples signedFeature weight ridge b = 0) : a = b := by
  have close := gradient_residual_bounds_parameter_error examples signedFeature weight ridge a b hweight positive hb
  rw [ha, norm_zero, zero_div] at close
  exact sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm close (norm_nonneg _)))

/-- An unrestricted stationary ridge head is already a linear combination
of the signed training features. This holds before any feature projection. -/
theorem stationary_head_as_training_combination {I : Type*} (examples : Finset I)
    (feature : I → E) (weight : I → ℝ) (ridge : ℝ) (head : E) (nonzero : ridge ≠ 0)
    (stationary : gradient examples feature weight ridge head = 0) :
    head = ∑ i ∈ examples, (-(ridge⁻¹ * (weight i * logisticSlope ⟪head, feature i⟫_ℝ))) • feature i := by
  let term := fun i => (weight i * logisticSlope ⟪head, feature i⟫_ℝ) • feature i
  change (∑ i ∈ examples, term i) + ridge • head = 0 at stationary
  have isolate : ridge • head = -(∑ i ∈ examples, term i) := by
    simpa only [neg_add_cancel_left, add_zero] using congrArg ((-(∑ i ∈ examples, term i)) + ·) stationary
  calc
    head = ridge⁻¹ • (ridge • head) := by rw [smul_smul, inv_mul_cancel₀ nonzero, one_smul]
    _ = ∑ i ∈ examples, (-(ridge⁻¹ * (weight i * logisticSlope ⟪head, feature i⟫_ℝ))) • feature i := by
      rw [isolate, smul_neg, Finset.smul_sum, ← Finset.sum_neg_distrib]
      simp only [term, smul_smul, neg_smul]

/-- A held-out difference orthogonal to all signed training features has
exactly zero score under the unrestricted stationary ridge head. -/
theorem stationary_head_ignores_orthogonal_feature {I : Type*} (examples : Finset I)
    (feature : I → E) (weight : I → ℝ) (ridge : ℝ) (head diff : E) (nonzero : ridge ≠ 0)
    (stationary : gradient examples feature weight ridge head = 0)
    (orthogonal : ∀ i ∈ examples, ⟪feature i, diff⟫_ℝ = 0) : ⟪head, diff⟫_ℝ = 0 := by
  conv_lhs => congr; rw [stationary_head_as_training_combination examples feature weight ridge head nonzero stationary]
  rw [sum_inner]
  apply Finset.sum_eq_zero
  intro i hi
  rw [real_inner_smul_left, orthogonal i hi, mul_zero]

/-- Exact repeated presentations with the same signed feature change only its
total weight in the ridge-logistic gradient. -/
theorem repeated_feature_gradient_collapse {I J : Type*} (examples : Finset I) (replicates : Finset J)
    (feature : I → E) (weight : I → J → ℝ) (ridge : ℝ) (head : E) :
    gradient (examples ×ˢ replicates) (fun i => feature i.1) (fun i => weight i.1 i.2) ridge head =
      gradient examples feature (fun i => ∑ j ∈ replicates, weight i j) ridge head := by
  unfold gradient
  congr 1
  rw [Finset.sum_product]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_mul, Finset.sum_smul]

def mixWeights {I : Type*} (native paired : I → ℝ) (η : ℝ) (i : I) : ℝ :=
  (1 - η) * native i + η * paired i

/-- The gradient perturbation caused by replacing native mass with pair mass
is exact, with the same ridge penalty in both objectives. -/
theorem mixed_gradient_difference {I : Type*} (examples : Finset I) (feature : I → E)
    (native paired : I → ℝ) (ridge s t : ℝ) (atParam : E) :
    gradient examples feature (mixWeights native paired t) ridge atParam -
      gradient examples feature (mixWeights native paired s) ridge atParam =
      (t - s) • (gradient examples feature paired 0 atParam - gradient examples feature native 0 atParam) := by
  unfold gradient mixWeights
  simp only [zero_smul, add_zero, add_sub_add_right_eq_sub]
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [← sub_smul, ← sub_smul, smul_smul]
  congr 1
  ring

/-- Holding the standardized features fixed, the previous endpoint's gradient
contrast bounds the stationary displacement for a different training mixture. -/
theorem mixed_objective_stationary_drift {I : Type*} (examples : Finset I) (feature : I → E)
    (native paired : I → ℝ) (ridge s t : ℝ) (previous current : E)
    (positive : 0 < ridge) (nonnegative : ∀ i ∈ examples, 0 ≤ mixWeights native paired t i)
    (oldStationary : gradient examples feature (mixWeights native paired s) ridge previous = 0)
    (newStationary : gradient examples feature (mixWeights native paired t) ridge current = 0) :
    ‖previous - current‖ ≤ |t - s| * ‖gradient examples feature paired 0 previous -
      gradient examples feature native 0 previous‖ / ridge := by
  have displacement := gradient_residual_bounds_parameter_error examples feature (mixWeights native paired t)
    ridge previous current nonnegative positive newStationary
  have contrast := mixed_gradient_difference examples feature native paired ridge s t previous
  rw [oldStationary, sub_zero] at contrast
  rw [contrast, norm_smul, Real.norm_eq_abs] at displacement
  exact displacement

/-- An inference decision whose score clears its parameter-induced error budget
has the same threshold decision under both parameter vectors. -/
theorem threshold_stable_under_parameter_error (candidate optimum feature : E) (τ radius : ℝ)
    (h : ‖candidate - optimum‖ ≤ radius)
    (separated : radius * ‖feature‖ < |⟪candidate, feature⟫_ℝ - τ|) :
    (τ ≤ ⟪candidate, feature⟫_ℝ) ↔ τ ≤ ⟪optimum, feature⟫_ℝ := by
  have cs := abs_real_inner_le_norm (candidate - optimum) feature
  rw [inner_sub_left] at cs
  have control := cs.trans (mul_le_mul_of_nonneg_right h (norm_nonneg feature))
  rcases le_total τ ⟪candidate, feature⟫_ℝ with yes | no
  · rw [abs_of_nonneg (sub_nonneg.mpr yes)] at separated
    have desired : τ ≤ ⟪optimum, feature⟫_ℝ := by linarith [(abs_le.mp control).2]
    exact iff_of_true yes desired
  · rw [abs_of_nonpos (sub_nonpos.mpr no)] at separated
    have nonneg : 0 ≤ radius * ‖feature‖ := mul_nonneg ((norm_nonneg _).trans h) (norm_nonneg _)
    have otherNo : ¬ τ ≤ ⟪optimum, feature⟫_ℝ := by
      linarith [(abs_le.mp control).1]
    have candidateNo : ¬ τ ≤ ⟪candidate, feature⟫_ℝ := by linarith
    exact iff_of_false candidateNo otherNo

/-- On sixteen papers, three independently improved papers leave more than
2.5% of exact bootstrap resamples with zero recovery. Four leave fewer. -/
theorem native_sixteen_paper_bootstrap_boundary :
    16 ^ 16 < 40 * 13 ^ 16 ∧ 40 * 12 ^ 16 < (16 ^ 16 : Nat) := by decide

/-- A fixed feature projection and a fitted affine readout can be folded into
one affine readout on the original hidden state in exact arithmetic. -/
theorem fold_projection_into_readout {I J : Type*} (inputs : Finset I) (coords : Finset J)
    (hidden : I → ℝ) (projection : I → J → ℝ) (weight : J → ℝ) (bias : ℝ) :
    (∑ j ∈ coords, (∑ i ∈ inputs, hidden i * projection i j) * weight j) + bias =
    (∑ i ∈ inputs, hidden i * (∑ j ∈ coords, projection i j * weight j)) + bias := by
  congr 1
  simp_rw [Finset.sum_mul, Finset.mul_sum, mul_assoc]
  exact Finset.sum_comm

noncomputable def directionWithHalfTies (insufficient sufficient : ℝ) : ℝ :=
  if sufficient < insufficient then 1 else if insufficient < sufficient then 0 else 1 / 2

/-- A question-only offset cancels under a counterfactual evidence edit when
the question is identical in both views, including exact ties. -/
theorem question_offset_preserves_paired_direction (removed sham prior : ℝ) :
    directionWithHalfTies (removed - prior) (sham - prior) = directionWithHalfTies removed sham := by
  simp [directionWithHalfTies]

/-- Opposite signs of the native-minus-supported length difference cancel
for any strictly monotone length-only score. -/
theorem balanced_length_signs_cancel (score : ℕ → ℝ) (monotone : StrictMono score ∨ StrictAnti score)
    (longerNative shorterSupported shorterNative longerSupported : ℕ)
    (up : shorterSupported < longerNative) (down : shorterNative < longerSupported) :
    directionWithHalfTies (score longerNative) (score shorterSupported) +
      directionWithHalfTies (score shorterNative) (score longerSupported) = 1 := by
  rcases monotone with increasing | decreasing
  · have hs := increasing up
    have hl := increasing down
    simp [directionWithHalfTies, hs, hl, hl.not_gt]
  · have hs := decreasing up
    have hl := decreasing down
    simp [directionWithHalfTies, hs, hl, hs.not_gt]

/-- Matching the context and token count makes any deterministic geometry-only
score tie across the two labels in the pair. -/
theorem geometry_only_pair_tie {Context : Type*} (score : Context → ℕ → ℝ)
    (c : Context) (n m : ℕ) (sameLength : n = m) :
    directionWithHalfTies (score c n) (score c m) = 1 / 2 := by
  simp [directionWithHalfTies, sameLength]

theorem geometry_only_weighted_direction {I Context : Type*} (pairs : Finset I)
    (score : Context → ℕ → ℝ) (context : I → Context) (insufficientLength sufficientLength : I → ℕ)
    (sameLength : ∀ i, insufficientLength i = sufficientLength i)
    (weights : I → ℝ) (total : ∑ i ∈ pairs, weights i = 1) :
    (∑ i ∈ pairs, weights i * directionWithHalfTies
      (score (context i) (insufficientLength i)) (score (context i) (sufficientLength i))) = 1 / 2 := by
  simp only [sameLength, directionWithHalfTies, lt_irrefl, if_false]
  rw [← Finset.sum_mul, total, one_mul]

/-- Once the nearest remaining length is too far ahead, every later length
also exceeds the tolerance. -/
theorem matching_gap_excludes_later_lengths (a b later tolerance : ℝ)
    (gap : tolerance < b - a) (ordered : b ≤ later) :
    ¬ |a - later| ≤ tolerance := by
  intro admissible
  linarith [(abs_le.mp admissible).1]

/-- Admissible crossing pairs can be uncrossed within the same tolerance. -/
theorem length_matching_uncrosses (a a' b b' tolerance : ℝ)
    (ha : a ≤ a') (hb : b ≤ b')
    (crossFirst : |a - b'| ≤ tolerance) (crossSecond : |a' - b| ≤ tolerance) :
    |a - b| ≤ tolerance ∧ |a' - b'| ≤ tolerance := by
  obtain ⟨lowFirst, highFirst⟩ := abs_le.mp crossFirst
  obtain ⟨lowSecond, highSecond⟩ := abs_le.mp crossSecond
  constructor <;> apply abs_le.mpr <;> constructor <;> linarith

/-- A first-decision override shortens a synchronous batch exactly when all
requests attaining its original maximum are overridden, if it ran beyond one step. -/
theorem synchronous_batch_saves_iff {Request : Type*} (batch : Finset Request)
    (steps : Request → ℕ) (override : Request → Bool) (long : 1 < batch.sup steps) :
    batch.sup (fun i => if override i then 1 else steps i) < batch.sup steps ↔
      ∀ i ∈ batch, steps i = batch.sup steps → override i = true := by
  constructor
  · intro shorter i hi longest
    cases decision : override i with
    | true => rfl
    | false =>
      have retained : steps i ≤ batch.sup (fun j => if override j then 1 else steps j) := by
        simpa [decision] using (Finset.le_sup (f := fun j => if override j then 1 else steps j) hi)
      exact (not_le_of_gt shorter (longest ▸ retained)).elim
  · intro allLongest
    apply Nat.lt_of_le_pred (by omega)
    apply Finset.sup_le
    intro i hi
    have upper : steps i ≤ batch.sup steps := Finset.le_sup hi
    cases choice : override i with
    | true => simp; omega
    | false =>
      have different : steps i ≠ batch.sup steps := by
        intro equal
        have rejected := allLongest i hi equal
        simp [choice] at rejected
      simp
      omega

end KAM.SufficiencyProbe
