import OpposingObjectives
import Mathlib.Analysis.Calculus.LocalExtr.Basic

/-! Equal total shared-positive mass in an antisymmetric pair of finite list losses. -/

namespace KAM.SharedMassBalance

open scoped BigOperators
open KAM.OpposingObjectives KAM.RidgeLikelihoodCertificate

noncomputable def sharedMass (p r : ℕ) : ℝ := (r : ℝ) / ((p : ℝ) + (r : ℝ))
noncomputable def balancedMass (p q r : ℕ) : ℝ := (sharedMass p r + sharedMass q r) / 2
noncomputable def mixedMean (mass shared exclusive : ℝ) : ℝ := mass * shared + (1 - mass) * exclusive

/-- The common mass is chosen to keep its exact aggregate across the twin. -/
theorem total_shared_mass_fixed (p q r : ℕ) :
    balancedMass p q r + balancedMass p q r = sharedMass p r + sharedMass q r := by
  unfold balancedMass
  ring

/-- Each endpoint with nonempty exclusive support leaves strictly positive exclusive mass. -/
theorem shared_mass_lt_one {p r : ℕ} (hp : 0 < p) : sharedMass p r < 1 := by
  have hp' : 0 < (p : ℝ) := by exact_mod_cast hp
  have hr : 0 ≤ (r : ℝ) := by positivity
  unfold sharedMass
  exact (div_lt_one (by linarith)).2 (by linarith)

/-- Balancing keeps the nonnegative mass strictly below one. -/
theorem balanced_mass_range {p q r : ℕ} (hp : 0 < p) (hq : 0 < q) :
    0 ≤ balancedMass p q r ∧ balancedMass p q r < 1 := by
  have pa : sharedMass p r < 1 := shared_mass_lt_one hp
  have pb : sharedMass q r < 1 := shared_mass_lt_one hq
  unfold balancedMass
  constructor
  · unfold sharedMass
    positivity
  · linarith

/-- A nonempty common positive group keeps strictly positive mass. -/
theorem balanced_mass_pos {p q r : ℕ} (hr : 0 < r) : 0 < balancedMass p q r := by
  have pr : 0 < (r : ℝ) := by exact_mod_cast hr
  unfold balancedMass sharedMass
  positivity

/-- With no common keys the method reduces to the unweighted exclusive means. -/
theorem no_shared_mass (p q : ℕ) : balancedMass p q 0 = 0 := by
  simp [balancedMass, sharedMass]

section Support

variable {C : Type*}

noncomputable def supportMean (a : C → ℝ) (s : Finset C) : ℝ := (∑ i ∈ s, a i) / (s.card : ℝ)

/-- Native uniform positive mass is the cardinality-weighted mixture of its two disjoint groups. -/
theorem uniform_gold_mean_decomposes [DecidableEq C] (a : C → ℝ) (exclusive shared : Finset C)
    (d : Disjoint exclusive shared) (positive : exclusive.Nonempty) :
    supportMean a (exclusive ∪ shared) =
      mixedMean (sharedMass exclusive.card shared.card) (supportMean a shared) (supportMean a exclusive) := by
  have hp : (0 : ℝ) < (exclusive.card : ℝ) := by exact_mod_cast positive.card_pos
  by_cases hs : shared = ∅
  · simp [hs, mixedMean, sharedMass, supportMean]
  have hr : (0 : ℝ) < (shared.card : ℝ) := by exact_mod_cast (Finset.nonempty_iff_ne_empty.mpr hs).card_pos
  have total : (0 : ℝ) < (exclusive.card : ℝ) + (shared.card : ℝ) := by linarith
  unfold supportMean mixedMean sharedMass
  rw [Finset.sum_union d, Finset.card_union_of_disjoint d, Nat.cast_add]
  field_simp [ne_of_gt hp, ne_of_gt hr, ne_of_gt total]
  ring

/-- Uniform per-key redistribution implements the declared group-wise positive means. -/
theorem uniform_mass_logit_sum (a : C → ℝ) (exclusive shared : Finset C) (mass : ℝ) :
    (∑ i ∈ shared, (mass / (shared.card : ℝ)) * a i) +
      (∑ i ∈ exclusive, ((1 - mass) / (exclusive.card : ℝ)) * a i) =
    mixedMean mass (supportMean a shared) (supportMean a exclusive) := by
  unfold mixedMean supportMean
  simp only [← Finset.mul_sum]
  ring

/-- For nonempty groups the per-key allocation spends exactly the prescribed positive mass. -/
theorem uniform_mass_is_normalized (exclusive shared : Finset C) (mass : ℝ)
    (he : exclusive.Nonempty) (hs : shared.Nonempty) :
    (∑ _ ∈ shared, mass / (shared.card : ℝ)) +
      (∑ _ ∈ exclusive, (1 - mass) / (exclusive.card : ℝ)) = 1 := by
  have ep : (exclusive.card : ℝ) ≠ 0 := by exact_mod_cast he.card_pos.ne'
  have sp : (shared.card : ℝ) ≠ 0 := by exact_mod_cast hs.card_pos.ne'
  simp only [Finset.sum_const, nsmul_eq_mul]
  field_simp [ep, sp]
  ring

/-- Full balanced allocation remains normalized even when the common support is empty. -/
theorem balanced_weight_normalized (exclusive shared : Finset C) (other : ℕ) (he : exclusive.Nonempty) :
    let mass := balancedMass exclusive.card other shared.card
    (∑ _ ∈ shared, mass / (shared.card : ℝ)) +
      (∑ _ ∈ exclusive, (1 - mass) / (exclusive.card : ℝ)) = 1 := by
  by_cases hs : shared.Nonempty
  · exact uniform_mass_is_normalized _ _ _ he hs
  · have empty : shared = ∅ := Finset.not_nonempty_iff_eq_empty.mp hs
    have ep : (exclusive.card : ℝ) ≠ 0 := by exact_mod_cast he.card_pos.ne'
    rw [empty]
    simp [no_shared_mass, Finset.sum_const, nsmul_eq_mul, ep]

/-- Complete exclusive ordering forces the exclusive means to have the same strict order. -/
theorem exclusive_mean_strict (a : C → ℝ) (first second : Finset C)
    (hf : first.Nonempty) (hs : second.Nonempty)
    (ordered : ∀ i ∈ first, ∀ j ∈ second, a j < a i) :
    supportMean a second < supportMean a first := by
  have hp : (0 : ℝ) < (first.card : ℝ) := by exact_mod_cast hf.card_pos
  have hq : (0 : ℝ) < (second.card : ℝ) := by exact_mod_cast hs.card_pos
  have per (i : C) (hi : i ∈ first) : supportMean a second < a i := by
    have ord : (∑ j ∈ second, a j) < ∑ _ ∈ second, a i :=
      Finset.sum_lt_sum_of_nonempty hs (fun j hj => ordered i hi j hj)
    unfold supportMean
    apply (div_lt_iff₀ hq).2
    simpa [nsmul_eq_mul, mul_comm] using ord
  have sums : (∑ _ ∈ first, supportMean a second) < ∑ i ∈ first, a i :=
    Finset.sum_lt_sum_of_nonempty hf per
  unfold supportMean at ⊢
  apply (lt_div_iff₀ hp).2
  simpa [supportMean, nsmul_eq_mul, mul_comm] using sums

end Support

/-- Common-key means cancel exactly at matched total shared mass. -/
theorem balanced_tilt_formula (mass shared first second : ℝ) :
    (mixedMean mass shared second - mixedMean mass shared first) / 2 =
      (1 - mass) * (second - first) / 2 := by
  unfold mixedMean
  ring

/-- Unequal weights carry a shared-mean contribution, including the swapped control. -/
theorem unequal_tilt_formula (a b shared first second : ℝ) :
    (mixedMean b shared second - mixedMean a shared first) / 2 =
      ((b - a) * shared + (1 - b) * second - (1 - a) * first) / 2 := by
  unfold mixedMean
  ring

/-- The swapped control matches the total common weight, and balancing averages the two tilts. -/
theorem balance_is_native_swapped_mean (a b shared first second : ℝ) :
    (mixedMean ((a+b)/2) shared second - mixedMean ((a+b)/2) shared first) / 2 =
      (((mixedMean b shared second - mixedMean a shared first) / 2) +
       ((mixedMean a shared second - mixedMean b shared first) / 2)) / 2 := by
  unfold mixedMean
  ring

section ScalarLearning

variable {C : Type*} [Fintype C] [Nonempty C]

noncomputable def twinLoss (key : C → ℝ) (firstMean secondMean ridge w : ℝ) : ℝ :=
    (part key w - firstMean * w + (part (fun i => -key i) w + secondMean * w)) / 2 + (ridge/2)*w^2

noncomputable def twinSlope (key : C → ℝ) (firstMean secondMean ridge w : ℝ) : ℝ :=
    (partSlope key w - firstMean + (partSlope (fun i => -key i) w + secondMean)) / 2 + ridge*w

/-- The weighted positive means contribute a linear term to the actual finite list likelihood. -/
theorem twin_loss_derivative (key : C → ℝ) (firstMean secondMean ridge w : ℝ) :
    HasDerivAt (twinLoss key firstMean secondMean ridge) (twinSlope key firstMean secondMean ridge w) w := by
  have p := part_has_derivative key w
  have n := part_has_derivative (fun i => -key i) w
  have a := (hasDerivAt_id w).const_mul firstMean
  have b := (hasDerivAt_id w).const_mul secondMean
  have r := ((hasDerivAt_id w).pow 2).const_mul (ridge / 2)
  convert (((p.sub a).add (n.add b)).div_const 2).add r using 1
  simp only [twinSlope, id_eq, mul_one]
  ring

/-- At zero the two partition derivatives cancel even when positive weights differ. -/
theorem derivative_at_zero (key : C → ℝ) (firstMean secondMean ridge : ℝ) :
    deriv (twinLoss key firstMean secondMean ridge) 0 = (secondMean-firstMean)/2 := by
  rw [(twin_loss_derivative key firstMean secondMean ridge 0).deriv]
  simp [twinSlope, partSlope, moment, Finset.sum_neg_distrib]
  ring

private theorem part_slope_cont (key : C → ℝ) : Continuous (partSlope key) := by
  have eq : deriv (part key) = partSlope key := funext fun t => (part_has_derivative key t).deriv
  apply continuous_iff_continuousAt.mpr
  intro w
  rw [← eq]
  exact (log_partition_second_derivative (fun _ => 0) key w).continuousAt

/-- Positive ridge makes the total slope strictly increasing. -/
theorem twin_slope_strict_mono (key : C → ℝ) (firstMean secondMean ridge : ℝ) (hr : 0 < ridge) :
    StrictMono (twinSlope key firstMean secondMean ridge) := by
  intro x y h
  have v := part_slope_monotone key h.le
  have u := part_slope_monotone (fun i => -key i) h.le
  have r := mul_lt_mul_of_pos_left h hr
  unfold twinSlope
  linarith

private theorem slope_cont (key : C → ℝ) (firstMean secondMean ridge : ℝ) :
    Continuous (twinSlope key firstMean secondMean ridge) :=
  ((((part_slope_cont key).sub continuous_const).add
    ((part_slope_cont (fun i => -key i)).add continuous_const)).div_const 2).add
    (continuous_const.mul continuous_id)

/-- A strictly increasing continuous slope crosses zero because of the ridge term. -/
theorem twin_unique_stationary (key : C → ℝ) (firstMean secondMean ridge : ℝ) (hr : 0 < ridge) :
    ∃! w, twinSlope key firstMean secondMean ridge w = 0 := by
  let d := twinSlope key firstMean secondMean ridge 0
  let R := (|d|+1)/ridge
  have hR : 0 < R := div_pos (by linarith [abs_nonneg d]) hr
  have rR : ridge*R = |d|+1 := by
    dsimp [R]
    field_simp
  have lower : twinSlope key firstMean secondMean ridge (-R) ≤ d - ridge*R := by
    have leR : -R ≤ 0 := by linarith
    have p := part_slope_monotone key leR
    have n := part_slope_monotone (fun i => -key i) leR
    dsimp [d, twinSlope]
    linarith
  have upper : d + ridge*R ≤ twinSlope key firstMean secondMean ridge R := by
    have p := part_slope_monotone key hR.le
    have n := part_slope_monotone (fun i => -key i) hR.le
    dsimp [d, twinSlope]
    linarith
  rw [rR] at lower upper
  have bracket : (0:ℝ) ∈ Set.Icc (twinSlope key firstMean secondMean ridge (-R))
      (twinSlope key firstMean secondMean ridge R) :=
    ⟨by linarith [le_abs_self d], by linarith [neg_abs_le d]⟩
  obtain ⟨w,h⟩ := intermediate_value_univ (-R) R (slope_cont key firstMean secondMean ridge) bracket
  exact ⟨w,h,fun z hz => (twin_slope_strict_mono key firstMean secondMean ridge hr).injective (hz.trans h.symm)⟩

/-- The stationary point is the strict global minimum of the actual finite likelihood. -/
theorem stationary_is_strict_minimum (key : C → ℝ) (a b ridge w : ℝ) (hr : 0 < ridge)
    (hw : twinSlope key a b ridge w=0) (z : ℝ) (hz : z ≠ w) :
    twinLoss key a b ridge w < twinLoss key a b ridge z := by
  have diff : Differentiable ℝ (twinLoss key a b ridge) := fun t => (twin_loss_derivative key a b ridge t).differentiableAt
  have mono := twin_slope_strict_mono key a b ridge hr
  rcases lt_or_gt_of_ne hz with lower | upper
  · obtain ⟨c,hc,hs⟩ := exists_deriv_eq_slope _ lower diff.continuous.continuousOn diff.differentiableOn
    have negative := mono hc.2
    rw [hw] at negative
    rw [(twin_loss_derivative key a b ridge c).deriv] at hs
    rw [hs] at negative
    have numerator := (div_lt_iff₀ (sub_pos.mpr lower)).mp negative
    linarith
  · obtain ⟨c,hc,hs⟩ := exists_deriv_eq_slope _ upper diff.continuous.continuousOn diff.differentiableOn
    have positive := mono hc.1
    rw [hw] at positive
    rw [(twin_loss_derivative key a b ridge c).deriv] at hs
    rw [hs] at positive
    have numerator := (lt_div_iff₀ (sub_pos.mpr upper)).mp positive
    linarith

/-- Under strict exclusive ordering, equal shared weight gives a unique positive global minimizer. -/
theorem balanced_unique_positive_minimizer (key : C → ℝ) (mass shared first second ridge : ℝ)
    (mass_lt : mass < 1) (ordered_means : second < first) (hr : 0 < ridge) :
    ∃! w, 0 < w ∧ ∀ z, z ≠ w →
      twinLoss key (mixedMean mass shared first) (mixedMean mass shared second) ridge w <
      twinLoss key (mixedMean mass shared first) (mixedMean mass shared second) ridge z := by
  let a := mixedMean mass shared first
  let b := mixedMean mass shared second
  obtain ⟨w,hw,_⟩ := twin_unique_stationary key a b ridge hr
  have h0 : twinSlope key a b ridge 0 < 0 := by
    rw [← (twin_loss_derivative key a b ridge 0).deriv, derivative_at_zero]
    change (mixedMean mass shared second - mixedMean mass shared first) / 2 < 0
    rw [balanced_tilt_formula]
    exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (sub_pos.mpr mass_lt) (sub_neg.mpr ordered_means)) (by norm_num)
  have posw : 0 < w := (twin_slope_strict_mono key a b ridge hr).lt_iff_lt.mp (hw ▸ h0)
  have best := stationary_is_strict_minimum key a b ridge w hr hw
  refine ⟨w, ⟨posw,best⟩, ?_⟩
  intro z hz
  by_contra hne
  exact (not_lt_of_ge (hz.2 w (Ne.symm hne)).le) (best z hne)

end ScalarLearning

/-- The cardinality-balanced finite support loss has the exact exclusive-only derivative. -/
theorem finite_balanced_derivative {C : Type*} [Fintype C] [Nonempty C]
    (a : C → ℝ) (first second shared : Finset C) (ridge : ℝ) :
    let g := balancedMass first.card second.card shared.card
    deriv (twinLoss a (mixedMean g (supportMean a shared) (supportMean a first))
      (mixedMean g (supportMean a shared) (supportMean a second)) ridge) 0 =
      (1-g) * (supportMean a second - supportMean a first) / 2 := by
  dsimp only
  rw [derivative_at_zero, balanced_tilt_formula]

/-- A fully ordered finite exclusive product guarantees the positive strict global minimizer. -/
theorem finite_balanced_positive_minimizer {C : Type*} [Fintype C] [Nonempty C]
    (a : C → ℝ) (first second shared : Finset C) (ridge : ℝ) (hr : 0 < ridge)
    (hf : first.Nonempty) (hb : second.Nonempty)
    (ordered : ∀ i ∈ first, ∀ j ∈ second, a j < a i) :
    let g := balancedMass first.card second.card shared.card
    let f := twinLoss a (mixedMean g (supportMean a shared) (supportMean a first))
      (mixedMean g (supportMean a shared) (supportMean a second)) ridge
    ∃! w, 0 < w ∧ ∀ z, z ≠ w → f w < f z :=
  balanced_unique_positive_minimizer a _ _ _ _ ridge
    (balanced_mass_range hf.card_pos hb.card_pos).2 (exclusive_mean_strict a first second hf hb ordered) hr

/-- The exact E464 instance flips slope without deleting the common positive. -/
theorem e464_balanced_numeric (ridge : ℝ) :
    balancedMass 2 3 1 = 7/24 ∧
    deriv (twinLoss key (mixedMean (balancedMass 2 3 1) (-33) (3/2))
      (mixedMean (balancedMass 2 3 1) (-33) (-1)) ridge) 0 = -85/96 ∧
    deriv (twinLoss key (mixedMean (sharedMass 3 1) (-33) (3/2))
      (mixedMean (sharedMass 2 1) (-33) (-1)) ridge) 0 = -109/48 := by
  rw [derivative_at_zero, derivative_at_zero]
  norm_num [balancedMass, sharedMass, mixedMean]

end KAM.SharedMassBalance
