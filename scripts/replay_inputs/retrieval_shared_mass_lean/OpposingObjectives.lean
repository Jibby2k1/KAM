import RidgeLikelihoodCertificate
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum
import Lean.Elab.Tactic.Omega

namespace KAM.OpposingObjectives

open scoped BigOperators
open KAM.RidgeLikelihoodCertificate

/-- Original inventory, in the deterministic source order used for ties. -/
def key (i : Fin 6) : ℝ := match i.val with
  | 0 => 2
  | 1 => 1
  | 2 => 0
  | 3 => -1
  | 4 => -2
  | _ => -33

def firstGold (i : Fin 3) : Fin 6 := match i.val with
  | 0 => 0
  | 1 => 1
  | _ => 5

def secondGold (i : Fin 4) : Fin 6 := match i.val with
  | 0 => 2
  | 1 => 3
  | 2 => 4
  | _ => 5

def firstExclusive (i : Fin 2) : Fin 6 := match i.val with
  | 0 => 0
  | _ => 1

def secondExclusive (i : Fin 3) : Fin 6 := match i.val with
  | 0 => 2
  | 1 => 3
  | _ => 4

def gap (i : Fin 6) : ℝ := match i.val with
  | 0 => 2
  | 1 => 3
  | 2 => 4
  | 3 => 1
  | 4 => 2
  | _ => 3

noncomputable def positiveMean {n : ℕ} (gold : Fin n → Fin 6) : ℝ := (∑ i, key (gold i)) / (n : ℝ)

/-- The shared, extreme positive makes the mean of the smaller gold set lower. -/
theorem positive_means_exact : positiveMean firstGold = -10 ∧ positiveMean secondGold = -9 := by
  norm_num [positiveMean, firstGold, secondGold, key, Fin.sum_univ_succ, Fin.val_natCast]

theorem exclusive_gap_sum_exact : (∑ i, gap i) = 15 := by
  norm_num [gap, Fin.sum_univ_succ, Fin.val_natCast]

/-- The listed six gaps are the exact Cartesian product of exclusive-key differences. -/
theorem exclusive_gap_index_exact (a : Fin 2) (b : Fin 3) :
    gap ⟨3 * a.val + b.val, by omega⟩ = key (firstExclusive a) - key (secondExclusive b) := by
  fin_cases a <;> fin_cases b <;> norm_num [gap, key, firstExclusive, secondExclusive, Fin.val_natCast]

/-- Each auxiliary input uses exactly the half-sum of the opposing directed margins. -/
theorem exclusive_half_pooled_margin (a : Fin 2) (b : Fin 3) (w : ℝ) :
    ((key (firstExclusive a) * w - key (secondExclusive b) * w) +
      (-key (secondExclusive b) * w - -key (firstExclusive a) * w)) / 2 =
      gap ⟨3 * a.val + b.val, by omega⟩ * w := by
  rw [exclusive_gap_index_exact]
  ring

/-- One shared gold key enters the slope with unequal weight in the two gold sets. -/
theorem common_gold_weight_tilt (common : ℝ) :
    -(((3 + common) / 3) - ((-3 + common) / 4)) / 2 = -7 / 8 - common / 24 := by ring

/-- Removing the shared key from both gold sets yields the opposite zero-slope direction. -/
theorem exclusive_positive_means_zero_slope :
    -(positiveMean firstExclusive - positiveMean secondExclusive) / 2 = -5 / 4 := by
  norm_num [positiveMean, firstExclusive, secondExclusive, key, Fin.sum_univ_succ, Fin.val_natCast]

/-- Every signed exclusive gap is positive exactly when the scalar weight is positive. -/
theorem strict_twin_iff_positive (w : ℝ) :
    (∀ a b, (key (secondExclusive b)) * w < (key (firstExclusive a)) * w ∧
      -(key (firstExclusive a)) * w < -(key (secondExclusive b)) * w) ↔ 0 < w := by
  constructor
  · intro h
    have pair := (h 0 0).1
    norm_num [key, firstExclusive, secondExclusive, Fin.val_natCast] at pair
    linarith
  · intro hp a b
    have d : key (secondExclusive b) < key (firstExclusive a) := by
      fin_cases a <;> fin_cases b <;> norm_num [key, firstExclusive, secondExclusive, Fin.val_natCast]
    have first := mul_lt_mul_of_pos_right d hp
    exact ⟨first, by simpa only [neg_mul] using neg_lt_neg first⟩

/-- A stable cut admits scores before a discarded record, with smaller ordinal winning ties. -/
def StableCut (score : Fin 6 → ℝ) (selected : Finset (Fin 6)) : Prop :=
  selected.card = 5 ∧ ∀ a ∈ selected, ∀ b ∉ selected,
    score b < score a ∨ (score b = score a ∧ a < b)

private theorem last_cannot_appear (score : Fin 6 → ℝ) (selected : Finset (Fin 6))
    (cut : StableCut score selected) (all_before : ∀ i : Fin 6, i ≠ 5 →
      score 5 < score i ∨ (score 5 = score i ∧ i < 5)) :
    (5 : Fin 6) ∉ selected := by
  intro present
  have all : ∀ x : Fin 6, x ∈ selected := by
    intro x
    by_cases same : x = 5
    · simpa [same] using present
    by_contra absent
    rcases all_before x same with hb | ⟨hb, ix⟩ <;>
      rcases cut.2 5 present x absent with hs | ⟨hs, iy⟩
    · exact (lt_asymm hb) hs
    · exact (ne_of_lt hb) hs.symm
    · exact (ne_of_lt hs) hb.symm
    · exact (lt_asymm ix) iy
  have h := Finset.eq_univ_iff_forall.mpr all
  have c := cut.1
  rw [h, Finset.card_univ] at c
  norm_num at c

/-- No signed scalar value attains both complete@5 under fixed original-order ties. -/
theorem no_both_complete_at_five (w : ℝ) (left right : Finset (Fin 6))
    (lcut : StableCut (fun i => key i * w) left)
    (rcut : StableCut (fun i => -key i * w) right) :
    ¬ ((∀ j, firstGold j ∈ left) ∧ (∀ j, secondGold j ∈ right)) := by
  rintro ⟨hl, hr⟩
  rcases le_or_gt 0 w with above | below
  · have excluded : (5 : Fin 6) ∉ left := by
      apply last_cannot_appear _ _ lcut
      intro i different
      rcases above.eq_or_lt with h | h
      · have hi : i < (5 : Fin 6) := by
          fin_cases i <;> first | exact (different rfl).elim | norm_num [Fin.lt_def]
        exact Or.inr ⟨by simp [← h], hi⟩
      · left
        fin_cases i <;> first | exact (different rfl).elim | (norm_num [key, Fin.val_natCast]; linarith)
    exact excluded (by simpa [firstGold, Fin.val_natCast] using hl 2)
  · have excluded : (5 : Fin 6) ∉ right := by
      apply last_cannot_appear _ _ rcut
      intro i different
      left
      fin_cases i <;> first | exact (different rfl).elim | (norm_num [key, Fin.val_natCast]; linarith)
    exact excluded (by simpa [secondGold, Fin.val_natCast] using hr 3)

section Partition

variable {C : Type*} [Fintype C] [Nonempty C]

noncomputable def part (b : C → ℝ) (w : ℝ) : ℝ := Real.log (moment (fun _ => 0) b 0 w)
noncomputable def partSlope (b : C → ℝ) (w : ℝ) : ℝ :=
  moment (fun _ => 0) b 1 w / moment (fun _ => 0) b 0 w

theorem part_has_derivative (b : C → ℝ) (w : ℝ) : HasDerivAt (part b) (partSlope b w) w :=
  (moment_derivative (fun _ => 0) b 0 w).log (ne_of_gt (partition_pos _ _ _))

private theorem part_slope_derivative (b : C → ℝ) (w : ℝ) :
    HasDerivAt (partSlope b) (covariance (probabilities (fun _ => 0) b w) b b) w := by
  have equal : deriv (part b) = partSlope b := funext fun s => (part_has_derivative b s).deriv
  rw [← equal]
  exact log_partition_second_derivative (fun _ => 0) b w

theorem part_slope_monotone (b : C → ℝ) : Monotone (partSlope b) := by
  apply monotone_of_deriv_nonneg
  · intro w
    exact (part_slope_derivative b w).differentiableAt
  · intro w
    rw [(part_slope_derivative b w).deriv]
    exact covariance_diagonal_nonnegative _ _ (fun i => div_nonneg (Real.exp_nonneg _) (partition_pos _ _ _).le)

private theorem part_slope_continuous (b : C → ℝ) : Continuous (partSlope b) :=
  continuous_iff_continuousAt.mpr fun w => (part_slope_derivative b w).continuousAt

omit [Nonempty C] in
private theorem part_slope_zero (b : C → ℝ) : partSlope b 0 = (∑ i, b i) / (Fintype.card C : ℝ) := by
  simp [partSlope, moment]

end Partition

/-- Half-sum of the two list losses on exactly the gold sets from the example. -/
noncomputable def ordinaryLoss (w : ℝ) : ℝ :=
  (part key w - positiveMean firstGold * w +
    (part (fun i => -key i) w + positiveMean secondGold * w)) / 2

noncomputable def ordinarySlope (w : ℝ) : ℝ :=
  (partSlope key w - positiveMean firstGold +
    (partSlope (fun i => -key i) w + positiveMean secondGold)) / 2

/-- A two-class log-exponential partition is the exact softplus of the signed half-gap. -/
noncomputable def signedGap (sign : ℝ) (i : Fin 6) (flag : Bool) : ℝ := if flag then sign * gap i else 0

noncomputable def auxiliaryLoss (sign w : ℝ) : ℝ := (∑ i, part (signedGap sign i) w) / 6
noncomputable def auxiliarySlope (sign w : ℝ) : ℝ := (∑ i, partSlope (signedGap sign i) w) / 6

theorem auxiliary_is_softplus_average (sign w : ℝ) :
    auxiliaryLoss sign w = (∑ i, Real.log (1 + Real.exp (w * (sign * gap i)))) / 6 := by
  unfold auxiliaryLoss
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  simp [part, moment, signedGap, add_comm]

theorem ordinary_has_derivative (w : ℝ) : HasDerivAt ordinaryLoss (ordinarySlope w) w := by
  have p := part_has_derivative key w
  have n := part_has_derivative (fun i => -key i) w
  have a := (hasDerivAt_id w).const_mul (positiveMean firstGold)
  have b := (hasDerivAt_id w).const_mul (positiveMean secondGold)
  simpa only [ordinaryLoss, ordinarySlope, mul_one, id_eq] using ((p.sub a).add (n.add b)).div_const 2

theorem auxiliary_has_derivative (sign w : ℝ) : HasDerivAt (auxiliaryLoss sign) (auxiliarySlope sign w) w := by
  have pieces : HasDerivAt (fun s : ℝ => ∑ i, part (signedGap sign i) s)
      (∑ i, partSlope (signedGap sign i) w) w := by
    apply HasDerivAt.fun_sum
    intro i _
    exact part_has_derivative (signedGap sign i) w
  exact pieces.div_const 6

theorem ordinary_derivative_at_zero : deriv ordinaryLoss 0 = 1 / 2 := by
  rw [(ordinary_has_derivative 0).deriv]
  obtain ⟨g₁, g₂⟩ := positive_means_exact
  simp only [ordinarySlope, g₁, g₂, part_slope_zero, Finset.sum_neg_distrib, Fintype.card_fin]
  ring

theorem auxiliary_derivative_at_zero (sign : ℝ) : deriv (auxiliaryLoss sign) 0 = sign * (5 / 4) := by
  rw [(auxiliary_has_derivative sign 0).deriv]
  have term (i : Fin 6) : partSlope (signedGap sign i) 0 = sign * gap i / 2 := by
    rw [part_slope_zero, Fintype.sum_bool]
    norm_num [signedGap]
  simp only [auxiliarySlope, term]
  rw [← Finset.sum_div, ← Finset.mul_sum, exclusive_gap_sum_exact]
  ring

noncomputable def objective (sign coefficient ridge w : ℝ) : ℝ :=
  ordinaryLoss w + coefficient * auxiliaryLoss sign w + (ridge / 2) * w ^ 2
noncomputable def slope (sign coefficient ridge w : ℝ) : ℝ :=
  ordinarySlope w + coefficient * auxiliarySlope sign w + ridge * w

theorem objective_has_derivative (sign coefficient ridge w : ℝ) :
    HasDerivAt (objective sign coefficient ridge) (slope sign coefficient ridge w) w := by
  have reg := ((hasDerivAt_id w).pow 2).const_mul (ridge / 2)
  convert ((ordinary_has_derivative w).add ((auxiliary_has_derivative sign w).const_mul coefficient)).add reg
    using 1
  simp only [slope, id_eq]
  ring

theorem objective_derivative_at_zero (sign coefficient ridge : ℝ) :
    deriv (objective sign coefficient ridge) 0 = (2 + sign * 5 * coefficient) / 4 := by
  rw [(objective_has_derivative sign coefficient ridge 0).deriv]
  have o := ordinary_derivative_at_zero
  have a := auxiliary_derivative_at_zero sign
  rw [(ordinary_has_derivative 0).deriv] at o
  rw [(auxiliary_has_derivative sign 0).deriv] at a
  simp only [slope, o, a, mul_zero, add_zero]
  ring

private theorem ordinary_slope_monotone : Monotone ordinarySlope := by
  intro x y h
  have plus := part_slope_monotone key h
  have minus := part_slope_monotone (fun i => -key i) h
  unfold ordinarySlope
  linarith

private theorem auxiliary_slope_monotone (sign : ℝ) : Monotone (auxiliarySlope sign) := by
  intro x y h
  unfold auxiliarySlope
  have sum_le : (∑ i, partSlope (signedGap sign i) x) ≤ ∑ i, partSlope (signedGap sign i) y :=
    Finset.sum_le_sum (fun i _ => part_slope_monotone (signedGap sign i) h)
  linarith

/-- Ridge makes the derivative strictly increasing for every nonnegative auxiliary coefficient. -/
theorem objective_slope_strictly_increasing (sign coefficient ridge : ℝ)
    (hcoef : 0 ≤ coefficient) (hridge : 0 < ridge) : StrictMono (slope sign coefficient ridge) := by
  intro x y h
  have o := ordinary_slope_monotone h.le
  have a := mul_le_mul_of_nonneg_left (auxiliary_slope_monotone sign h.le) hcoef
  have r := mul_lt_mul_of_pos_left h hridge
  unfold slope
  linarith

private theorem slope_continuous (sign coefficient ridge : ℝ) : Continuous (slope sign coefficient ridge) := by
  have c₁ : Continuous ordinarySlope :=
    (((part_slope_continuous key).sub continuous_const).add
      ((part_slope_continuous (fun i => -key i)).add continuous_const)).div_const 2
  have c₂ : Continuous (auxiliarySlope sign) := by
    unfold auxiliarySlope
    exact (continuous_finset_sum _ (fun i _ => part_slope_continuous (signedGap sign i))).div_const 6
  exact (c₁.add (continuous_const.mul c₂)).add (continuous_const.mul continuous_id)

/-- The strictly increasing derivative has one stationary point on the entire real line. -/
theorem unique_stationary_point (sign coefficient ridge : ℝ) (hcoef : 0 ≤ coefficient) (hridge : 0 < ridge) :
    ∃! w, slope sign coefficient ridge w = 0 := by
  let d := ordinarySlope 0 + coefficient * auxiliarySlope sign 0
  let R := (|d| + 1) / ridge
  have pR : 0 < R := div_pos (by linarith [abs_nonneg d]) hridge
  have product : ridge * R = |d| + 1 := by
    dsimp [R]
    field_simp
  have hlo : slope sign coefficient ridge (-R) ≤ d - ridge * R := by
    have o := ordinary_slope_monotone (show -R ≤ 0 by linarith)
    have a := mul_le_mul_of_nonneg_left (auxiliary_slope_monotone sign (show -R ≤ 0 by linarith)) hcoef
    unfold slope
    dsimp [d]
    linarith
  have hhi : d + ridge * R ≤ slope sign coefficient ridge R := by
    have o := ordinary_slope_monotone pR.le
    have a := mul_le_mul_of_nonneg_left (auxiliary_slope_monotone sign pR.le) hcoef
    unfold slope
    dsimp [d]
    linarith
  rw [product] at hlo hhi
  have bracket : (0 : ℝ) ∈ Set.Icc (slope sign coefficient ridge (-R)) (slope sign coefficient ridge R) :=
    ⟨by linarith [le_abs_self d], by linarith [neg_abs_le d]⟩
  obtain ⟨w, h⟩ := intermediate_value_univ (-R) R (slope_continuous sign coefficient ridge) bracket
  refine ⟨w, h, fun z hz => ?_⟩
  exact (objective_slope_strictly_increasing sign coefficient ridge hcoef hridge).injective (hz.trans h.symm)

/-- At the stationary point the objective is strictly smaller than at every other weight. -/
theorem stationary_is_strict_global_minimum (sign coefficient ridge w : ℝ)
    (hcoef : 0 ≤ coefficient) (hridge : 0 < ridge) (stationary : slope sign coefficient ridge w = 0)
    (other : ℝ) (distinct : other ≠ w) : objective sign coefficient ridge w < objective sign coefficient ridge other := by
  have diff : Differentiable ℝ (objective sign coefficient ridge) :=
    fun t => (objective_has_derivative sign coefficient ridge t).differentiableAt
  have mono := objective_slope_strictly_increasing sign coefficient ridge hcoef hridge
  rcases lt_or_gt_of_ne distinct with lower | upper
  · obtain ⟨c, hc, hs⟩ := exists_deriv_eq_slope _ lower diff.continuous.continuousOn diff.differentiableOn
    have negative := mono hc.2
    rw [stationary] at negative
    rw [(objective_has_derivative sign coefficient ridge c).deriv] at hs
    rw [hs] at negative
    have numerator := (div_lt_iff₀ (sub_pos.mpr lower)).mp negative
    linarith
  · obtain ⟨c, hc, hs⟩ := exists_deriv_eq_slope _ upper diff.continuous.continuousOn diff.differentiableOn
    have positive := mono hc.1
    rw [stationary] at positive
    rw [(objective_has_derivative sign coefficient ridge c).deriv] at hs
    rw [hs] at positive
    have numerator := (lt_div_iff₀ (sub_pos.mpr upper)).mp positive
    linarith

private theorem slope_zero_exact (sign coefficient ridge : ℝ) :
    slope sign coefficient ridge 0 = (2 + sign * 5 * coefficient) / 4 :=
  (objective_has_derivative sign coefficient ridge 0).deriv.symm.trans (objective_derivative_at_zero sign coefficient ridge)

/-- The aligned objective prefers strict ranking exactly above lambda = 2/5. -/
theorem aligned_threshold_exact (coefficient ridge w : ℝ) (hcoef : 0 ≤ coefficient) (hridge : 0 < ridge)
    (stationary : slope (-1) coefficient ridge w = 0) :
    (0 < w ↔ 2 / 5 < coefficient) ∧ (w = 0 ↔ coefficient = 2 / 5) ∧ (w < 0 ↔ coefficient < 2 / 5) := by
  have mono := objective_slope_strictly_increasing (-1) coefficient ridge hcoef hridge
  have zero := slope_zero_exact (-1) coefficient ridge
  constructor
  · rw [← mono.lt_iff_lt (a := 0) (b := w), stationary, zero]
    constructor <;> intro h <;> linarith
  constructor
  · constructor
    · intro h
      rw [h, zero] at stationary
      linarith
    · intro h
      apply mono.injective
      rw [stationary, zero, h]
      norm_num
  · rw [← mono.lt_iff_lt (a := w) (b := 0), stationary, zero]
    constructor <;> intro h <;> linarith

/-- Swapping all directional labels never gives the preferred strict sign at a nonnegative coefficient. -/
theorem swapped_stationary_is_negative (coefficient ridge w : ℝ) (hcoef : 0 ≤ coefficient) (hridge : 0 < ridge)
    (stationary : slope 1 coefficient ridge w = 0) : w < 0 := by
  have mono := objective_slope_strictly_increasing 1 coefficient ridge hcoef hridge
  rw [← mono.lt_iff_lt (a := w) (b := 0), stationary, slope_zero_exact]
  linarith

end KAM.OpposingObjectives
