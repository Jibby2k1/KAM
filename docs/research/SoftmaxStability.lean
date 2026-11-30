import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Module.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
### Score perturbations on a common finite attention support

The premise bounds the *real* scores on an identical nonempty key set. It
can be supplied by a numerical or representation bound. Values are held
fixed in the final read error statement.
-/

namespace KAM.SoftmaxStability

open scoped BigOperators

noncomputable def partition {I : Type*} (keys : Finset I) (score : I → ℝ) : ℝ :=
  ∑ i ∈ keys, Real.exp (score i)

noncomputable def probability {I : Type*} (keys : Finset I) (score : I → ℝ) (i : I) : ℝ :=
  Real.exp (score i) / partition keys score

theorem partition_positive {I : Type*} (keys : Finset I) (score : I → ℝ) (nonempty : keys.Nonempty) :
    0 < partition keys score := by
  unfold partition
  exact Finset.sum_pos (fun i _ => Real.exp_pos (score i)) nonempty

theorem probability_normalized {I : Type*} (keys : Finset I) (score : I → ℝ) (nonempty : keys.Nonempty) :
    (∑ i ∈ keys, probability keys score i) = 1 := by
  simp only [probability, div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ (partition_positive keys score nonempty).ne'

noncomputable def groupMass {I : Type*} (keys group : Finset I) (score : I → ℝ) : ℝ :=
  ∑ i ∈ group, probability keys score i

theorem group_mass_partition_ratio {I : Type*} (keys group : Finset I) (score : I → ℝ) :
    groupMass keys group score = partition group score / partition keys score := by
  simp only [groupMass, probability, partition, div_eq_mul_inv, ← Finset.sum_mul]

/-- Increasing inverse temperature multiplies a low-score partition by at most the
    exponential of its score threshold times the temperature change. -/
theorem scaled_partition_upper {I : Type*} (keys : Finset I) (score : I → ℝ)
    (β δ threshold : ℝ) (step : 0 ≤ δ) (below : ∀ i ∈ keys, score i ≤ threshold) :
    partition keys (fun i => (β + δ) * score i) ≤
      Real.exp (δ * threshold) * partition keys (fun i => β * score i) := by
  unfold partition
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i hi
  change Real.exp ((β + δ) * score i) ≤ Real.exp (δ * threshold) * Real.exp (β * score i)
  rw [← Real.exp_add, add_mul]
  apply Real.exp_le_exp.mpr
  nlinarith [mul_le_mul_of_nonneg_left (below i hi) step]

/-- Increasing inverse temperature multiplies a high-score partition by at least the
    exponential of its score threshold times the temperature change. -/
theorem scaled_partition_lower {I : Type*} (keys : Finset I) (score : I → ℝ)
    (β δ threshold : ℝ) (step : 0 ≤ δ) (above : ∀ i ∈ keys, threshold ≤ score i) :
    Real.exp (δ * threshold) * partition keys (fun i => β * score i) ≤
      partition keys (fun i => (β + δ) * score i) := by
  unfold partition
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i hi
  change Real.exp (δ * threshold) * Real.exp (β * score i) ≤ Real.exp ((β + δ) * score i)
  rw [← Real.exp_add, add_mul]
  apply Real.exp_le_exp.mpr
  nlinarith [mul_le_mul_of_nonneg_left (above i hi) step]

/-- With a score gap g at the selection boundary, raising inverse temperature by δ
    reduces discarded-to-retained odds by a factor of at most exp(-δg). -/
theorem inverse_temperature_tail_odds {I : Type*} (keep drop : Finset I) (score : I → ℝ)
    (β δ threshold gap : ℝ) (step : 0 ≤ δ) (nonempty : keep.Nonempty)
    (above : ∀ i ∈ keep, threshold + gap ≤ score i) (below : ∀ i ∈ drop, score i ≤ threshold) :
    partition drop (fun i => (β + δ) * score i) / partition keep (fun i => (β + δ) * score i) ≤
      Real.exp (-(δ * gap)) * (partition drop (fun i => β * score i) / partition keep (fun i => β * score i)) := by
  let a := partition drop (fun i => β * score i)
  let b := partition keep (fun i => β * score i)
  let B := partition keep (fun i => (β + δ) * score i)
  have ha : 0 ≤ a := Finset.sum_nonneg (fun i _ => (Real.exp_pos (β * score i)).le)
  have hb : 0 < b := partition_positive _ _ nonempty
  have hB : 0 < B := partition_positive _ _ nonempty
  have down : Real.exp (δ * (threshold + gap)) * b ≤ B :=
    scaled_partition_lower keep score β δ (threshold + gap) step above
  calc
    _ ≤ (Real.exp (δ * threshold) * a) / B :=
      div_le_div_of_nonneg_right (scaled_partition_upper drop score β δ threshold step below) hB.le
    _ ≤ (Real.exp (δ * threshold) * a) / (Real.exp (δ * (threshold + gap)) * b) :=
      div_le_div_of_nonneg_left (mul_nonneg (Real.exp_pos _).le ha) (mul_pos (Real.exp_pos _) hb) down
    _ = _ := by
      rw [← div_mul_div_comm, ← Real.exp_sub]
      congr 2
      ring

theorem appended_partition {I : Type*} [DecidableEq I] (original added : Finset I) (score : I → ℝ)
    (disjoint : Disjoint original added) :
    partition (original ∪ added) score = partition original score + partition added score := by
  exact Finset.sum_union disjoint

/-- The coefficient of an attention segment can be computed from log partition
    values without exponentiating either absolute log partition. -/
theorem merge_mass_from_log_gap (left right : ℝ) :
    Real.exp left / (Real.exp left + Real.exp right) =
      1 / (1 + Real.exp (right - left)) := by
  rw [Real.exp_sub]
  field_simp [ne_of_gt (Real.exp_pos left), (by positivity : 0 < Real.exp left + Real.exp right).ne']

/-- Two separately normalized disjoint reads combine with their exact partition weights. -/
theorem merge_disjoint_normalized_reads {I : Type*} [DecidableEq I] (left right : Finset I)
    (score value : I → ℝ) (separate : Disjoint left right) (hl : left.Nonempty) (hr : right.Nonempty) :
    ((∑ i ∈ left ∪ right, Real.exp (score i) * value i) / partition (left ∪ right) score) =
      (partition left score / (partition left score + partition right score)) *
        ((∑ i ∈ left, Real.exp (score i) * value i) / partition left score) +
      (partition right score / (partition left score + partition right score)) *
        ((∑ i ∈ right, Real.exp (score i) * value i) / partition right score) := by
  rw [Finset.sum_union separate, appended_partition left right score separate]
  have lp := partition_positive left score hl
  have rp := partition_positive right score hr
  field_simp [lp.ne', rp.ne', (add_pos lp rp).ne']

theorem remaining_mass_ratio {I : Type*} [DecidableEq I] (original added : Finset I) (score : I → ℝ)
    (disjoint : Disjoint original added) (nonempty : original.Nonempty) :
    1 - groupMass (original ∪ added) added score =
      partition original score / partition (original ∪ added) score := by
  have positive := partition_positive (original ∪ added) score (nonempty.mono Finset.subset_union_left)
  rw [group_mass_partition_ratio]
  field_simp [positive.ne']
  rw [appended_partition original added score disjoint]
  ring

/-- New keys dilute every existing probability by one common factor if the original scores stay fixed. -/
theorem appended_probability_dilution {I : Type*} [DecidableEq I] (original added : Finset I)
    (score : I → ℝ) (disjoint : Disjoint original added) (nonempty : original.Nonempty) (key : I) :
    probability (original ∪ added) score key =
      probability original score key * (1 - groupMass (original ∪ added) added score) := by
  rw [remaining_mass_ratio original added score disjoint nonempty]
  have old := partition_positive original score nonempty
  have all := partition_positive (original ∪ added) score (nonempty.mono Finset.subset_union_left)
  unfold probability
  field_simp [old.ne', all.ne']

theorem appended_group_dilution {I : Type*} [DecidableEq I] (original added group : Finset I)
    (score : I → ℝ) (disjoint : Disjoint original added) (nonempty : original.Nonempty) :
    groupMass (original ∪ added) group score =
      groupMass original group score * (1 - groupMass (original ∪ added) added score) := by
  rw [groupMass, groupMass]
  simp_rw [appended_probability_dilution original added score disjoint nonempty]
  rw [Finset.sum_mul]

/-- Renormalizing after removing the newly added keys recovers the original distribution. -/
theorem conditioned_original_group {I : Type*} [DecidableEq I] (original added group : Finset I)
    (score : I → ℝ) (disjoint : Disjoint original added) (nonempty : original.Nonempty) :
    groupMass (original ∪ added) group score / (1 - groupMass (original ∪ added) added score) =
      groupMass original group score := by
  have positive : 0 < 1 - groupMass (original ∪ added) added score := by
    rw [remaining_mass_ratio original added score disjoint nonempty]
    exact div_pos (partition_positive original score nonempty)
      (partition_positive (original ∪ added) score (nonempty.mono Finset.subset_union_left))
  calc
    _ = (groupMass original group score * (1 - groupMass (original ∪ added) added score)) /
        (1 - groupMass (original ∪ added) added score) := by
      congr 1
      exact appended_group_dilution original added group score disjoint nonempty
    _ = _ := mul_div_cancel_right₀ _ positive.ne'

/-- Exact separation of same-key redistribution from appended-key dilution in a mass difference. -/
theorem redistribution_and_dilution {I : Type*} [DecidableEq I] (original added group : Finset I)
    (before after : I → ℝ) (disjoint : Disjoint original added) (nonempty : original.Nonempty) :
    groupMass original group before - groupMass (original ∪ added) group after =
      (groupMass original group before - groupMass original group after) +
      groupMass original group after * groupMass (original ∪ added) added after := by
  rw [appended_group_dilution original added group after disjoint nonempty]
  ring

theorem partition_lower {I : Type*} (keys : Finset I) (before after : I → ℝ) (ε : ℝ)
    (bound : ∀ i ∈ keys, |after i - before i| ≤ ε) :
    Real.exp (-ε) * partition keys before ≤ partition keys after := by
  unfold partition
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i hi
  rw [← Real.exp_add]
  apply Real.exp_le_exp.mpr
  linarith [(abs_le.mp (bound i hi)).1]

/-- A uniform score perturbation yields an explicit row probability ratio bound. -/
theorem probability_ratio_upper {I : Type*} (keys : Finset I) (before after : I → ℝ) (ε : ℝ)
    (nonempty : keys.Nonempty) (bound : ∀ i ∈ keys, |after i - before i| ≤ ε) {i : I} (hi : i ∈ keys) :
    probability keys after i ≤ Real.exp (2 * ε) * probability keys before i := by
  have numerator : Real.exp (after i) ≤ Real.exp ε * Real.exp (before i) := by
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (bound i hi)).2])
  have denom := partition_lower keys before after ε bound
  have denomPos := mul_pos (Real.exp_pos (-ε)) (partition_positive keys before nonempty)
  unfold probability
  calc
    _ ≤ (Real.exp ε * Real.exp (before i)) / partition keys after :=
        div_le_div_of_nonneg_right numerator (partition_positive keys after nonempty).le
    _ ≤ (Real.exp ε * Real.exp (before i)) / (Real.exp (-ε) * partition keys before) :=
        div_le_div_of_nonneg_left (by positivity) denomPos denom
    _ = _ := by
      rw [Real.exp_neg, two_mul, Real.exp_add, div_eq_mul_inv, mul_inv_rev, inv_inv, div_eq_mul_inv]
      ring

theorem symmetric_ratio_controls_difference (p q scale : ℝ) (atLeastOne : 1 ≤ scale)
    (pq : p ≤ scale * q) (qp : q ≤ scale * p) :
    |p - q| ≤ (scale - 1)/(scale + 1) * (p + q) := by
  rw [div_mul_eq_mul_div]
  apply (le_div_iff₀ (by linarith : 0 < scale + 1)).mpr
  by_cases side : 0 ≤ p - q
  · rw [abs_of_nonneg side]
    nlinarith [pq]
  · rw [abs_of_neg (lt_of_not_ge side)]
    nlinarith [qp]

noncomputable def driftFactor (ε : ℝ) : ℝ := (Real.exp (2*ε)-1) / (Real.exp (2*ε)+1)

/-- The row's total absolute probability change is bounded independently of key count. -/
theorem row_change_bound {I : Type*} (keys : Finset I) (before after : I → ℝ) (ε : ℝ)
    (nonempty : keys.Nonempty) (nonnegative : 0 ≤ ε)
    (bound : ∀ i ∈ keys, |after i - before i| ≤ ε) :
    (∑ i ∈ keys, |probability keys after i - probability keys before i|) ≤ 2 * driftFactor ε := by
  have flipped : ∀ i ∈ keys, |before i - after i| ≤ ε := by
    intro i hi
    rw [abs_sub_comm]
    exact bound i hi
  have scale : 1 ≤ Real.exp (2*ε) := by
    rw [← Real.exp_zero]
    apply Real.exp_le_exp.mpr
    positivity
  calc
    _ ≤ ∑ i ∈ keys, driftFactor ε * (probability keys after i + probability keys before i) := by
      apply Finset.sum_le_sum
      intro i mi
      exact symmetric_ratio_controls_difference _ _ _ scale
        (probability_ratio_upper keys before after ε nonempty bound mi)
        (probability_ratio_upper keys after before ε nonempty flipped mi)
    _ = _ := by
      rw [← Finset.mul_sum, Finset.sum_add_distrib, probability_normalized keys after nonempty,
        probability_normalized keys before nonempty]
      ring

theorem absolute_deviation_chord (lower upper center weight : ℝ)
    (h₁ : lower ≤ center) (h₂ : center ≤ upper) (h₃ : lower ≤ weight) (h₄ : weight ≤ upper) :
    (upper-lower) * |weight-center| ≤
      (upper-weight)*(center-lower) + (weight-lower)*(upper-center) := by
  by_cases h : 0 ≤ weight-center
  · rw [abs_of_nonneg h]
    nlinarith [mul_nonneg (sub_nonneg.mpr h₄) (sub_nonneg.mpr h₁)]
  · rw [abs_of_neg (lt_of_not_ge h)]
    nlinarith [mul_nonneg (sub_nonneg.mpr h₃) (sub_nonneg.mpr h₂)]

theorem expected_deviation_bound {I : Type*} (keys : Finset I) (mass weight : I → ℝ)
    (lower upper center : ℝ) (norm : (∑ i ∈ keys, mass i) = 1)
    (mean : (∑ i ∈ keys, mass i * weight i) = center)
    (h₁ : lower ≤ center) (h₂ : center ≤ upper)
    (range : ∀ i ∈ keys, lower ≤ weight i ∧ weight i ≤ upper)
    (nonnegative : ∀ i ∈ keys, 0 ≤ mass i) :
    (upper-lower)*(∑ i ∈ keys, mass i*|weight i-center|) ≤ 2*(upper-center)*(center-lower) := by
  have upperMean : (∑ i ∈ keys, mass i*(upper-weight i)) = upper-center := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, norm, mean, one_mul]
  have lowerMean : (∑ i ∈ keys, mass i*(weight i-lower)) = center-lower := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, norm, mean, one_mul]
  rw [Finset.mul_sum]
  calc
    _ ≤ ∑ i ∈ keys, ((mass i*(upper-weight i))*(center-lower) + (mass i*(weight i-lower))*(upper-center)) := by
      apply Finset.sum_le_sum
      intro i hi
      have h := mul_le_mul_of_nonneg_left (absolute_deviation_chord lower upper center (weight i) h₁ h₂
        (range i hi).1 (range i hi).2) (nonnegative i hi)
      nlinarith
    _ = _ := by
      rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul, upperMean, lowerMean]
      ring

noncomputable def sharpFactor (ε : ℝ) : ℝ := (Real.exp ε - 1) / (Real.exp ε + 1)

/-- Uniform score error at most ε changes total softmax mass by at most
    2 (exp(ε) - 1) / (exp(ε) + 1). -/
theorem row_change_sharp_bound {I : Type*} (keys : Finset I) (before after : I → ℝ) (ε : ℝ)
    (nonempty : keys.Nonempty) (nonnegative : 0 ≤ ε)
    (bound : ∀ i ∈ keys, |after i-before i| ≤ ε) :
    (∑ i ∈ keys, |probability keys after i - probability keys before i|) ≤ 2 * sharpFactor ε := by
  rcases eq_or_lt_of_le nonnegative with zero | positive
  · subst ε
    simpa [sharpFactor, driftFactor] using row_change_bound keys before after 0 nonempty le_rfl bound
  let a := Real.exp ε
  let b := Real.exp (-ε)
  let p := probability keys before
  let q := probability keys after
  let w := fun i => Real.exp (after i-before i)
  let center := partition keys after / partition keys before
  have hbefore := partition_positive keys before nonempty
  have hafter := partition_positive keys after nonempty
  have hcenter : 0 < center := div_pos hafter hbefore
  have ha : 0 < a := Real.exp_pos _
  have h₁ : 1 < a := by
    rw [← Real.exp_zero]
    exact Real.exp_lt_exp.mpr positive
  have h₂ : b < a := Real.exp_lt_exp.mpr (by linarith)
  have prod : a*b=1 := by
    dsimp [a,b]
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have range : ∀ i ∈ keys, b ≤ w i ∧ w i ≤ a := by
    intro i hi
    exact ⟨Real.exp_le_exp.mpr (abs_le.mp (bound i hi)).1, Real.exp_le_exp.mpr (abs_le.mp (bound i hi)).2⟩
  have posMass : ∀ i, 0 ≤ p i := fun i => (div_pos (Real.exp_pos (before i)) hbefore).le
  have p_w : ∀ i, p i * w i = Real.exp (after i)/partition keys before := by
    intro i
    dsimp [p,w,probability]
    rw [div_mul_eq_mul_div, ← Real.exp_add]
    have shift : before i + (after i-before i)=after i := by ring
    rw [shift]
  have mean : (∑ i ∈ keys, p i * w i) = center := by
    simp only [p_w,div_eq_mul_inv,← Finset.sum_mul,center,partition]
  have normalized : (∑ i ∈ keys, p i) = 1 := probability_normalized keys before nonempty
  have b_center : b ≤ center := by
    have h := Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (range i hi).1 (posMass i))
    rwa [← Finset.sum_mul, normalized, one_mul, mean] at h
  have center_a : center ≤ a := by
    have h := Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (range i hi).2 (posMass i))
    rwa [← Finset.sum_mul, normalized, one_mul, mean] at h
  have ratio : ∀ i, center * q i = p i * w i := by
    intro i
    rw [p_w]
    dsimp [center,q,probability]
    field_simp [hbefore.ne', hafter.ne']
  have identity : (∑ i ∈ keys, p i*|w i-center|) = center * (∑ i ∈ keys, |q i-p i|) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    calc
      _ = |p i * (w i-center)| := by rw [abs_mul, abs_of_nonneg (posMass i)]
      _ = |center * (q i-p i)| := by congr 1; rw [mul_sub, mul_sub,ratio]; ring
      _ = _ := by rw [abs_mul, abs_of_pos hcenter]
  have chord := expected_deviation_bound keys p w b a center normalized mean b_center center_a range
    (fun i _ => posMass i)
  rw [identity] at chord
  have optimum : 2*(a-center)*(center-b) ≤ 2*center*(a+b-2) := by
    nlinarith [sq_nonneg (center-1)]
  have canceled : (a-b)*(∑ i ∈ keys, |q i-p i|) ≤ 2*(a+b-2) := by
    apply (mul_le_mul_iff_right₀ hcenter).mp
    calc
      _ = (a-b)*(center*(∑ i ∈ keys, |q i-p i|)) := by ring
      _ ≤ 2*center*(a+b-2) := chord.trans optimum
      _ = _ := by ring
  have fraction : (a+b-2)/(a-b) = (a-1)/(a+1) := by
    apply (div_eq_div_iff (sub_pos.mpr h₂).ne' (by linarith : a+1 ≠ 0)).mpr
    nlinarith
  change (∑ i ∈ keys, |q i-p i|) ≤ 2 * ((a-1)/(a+1))
  rw [← fraction, ← mul_div_assoc]
  apply (le_div_iff₀ (sub_pos.mpr h₂)).mpr
  simpa only [mul_comm (a-b)] using canceled

/-- Two keys with opposing score shifts attain the uniform row bound. -/
theorem two_keys_attain_row_change (ε : ℝ) (nonnegative : 0 ≤ ε) :
    ∃ before after : Bool → ℝ,
      (∀ i, |after i-before i| = ε) ∧
      (∑ i : Bool, |probability Finset.univ after i - probability Finset.univ before i|) = 2 * sharpFactor ε := by
  let before : Bool → ℝ := fun i => if i then ε else 0
  let after : Bool → ℝ := fun i => if i then 0 else ε
  refine ⟨before,after,?_,?_⟩
  · intro i
    cases i <;> simp [before,after,abs_of_nonneg nonnegative,abs_of_nonpos (neg_nonpos.mpr nonnegative)]
  · have keys : (Finset.univ : Finset Bool) = {false,true} := by decide
    have scale : 1 ≤ Real.exp ε := by
      rw [← Real.exp_zero]
      exact Real.exp_le_exp.mpr nonnegative
    have step : |Real.exp ε/(1+Real.exp ε) - (1+Real.exp ε)⁻¹| = sharpFactor ε := by
      rw [← one_div (1+Real.exp ε), ← sub_div, add_comm 1]
      exact abs_of_nonneg (div_nonneg (sub_nonneg.mpr scale) (by positivity))
    have reverse : |(1+Real.exp ε)⁻¹ - Real.exp ε/(1+Real.exp ε)| = sharpFactor ε := by
      rw [abs_sub_comm]
      exact step
    simp [keys,probability,partition,before,after,add_comm,step,reverse,two_mul]

/-- Bounded fixed values turn score stability into a bound on readout error. -/
theorem value_read_change_bound {I V : Type*} [SeminormedAddCommGroup V] [NormedSpace ℝ V]
    (keys : Finset I) (before after : I → ℝ) (value : I → V) (ε radius : ℝ)
    (nonempty : keys.Nonempty) (errNonnegative : 0 ≤ ε) (radiusNonnegative : 0 ≤ radius)
    (scoreBound : ∀ i ∈ keys, |after i - before i| ≤ ε) (valueBound : ∀ i ∈ keys, ‖value i‖ ≤ radius) :
    ‖(∑ i ∈ keys, probability keys after i • value i) - (∑ i ∈ keys, probability keys before i • value i)‖ ≤
      2 * sharpFactor ε * radius := by
  rw [← Finset.sum_sub_distrib]
  simp only [← sub_smul]
  calc
    _ ≤ ∑ i ∈ keys, ‖(probability keys after i - probability keys before i) • value i‖ := norm_sum_le _ _
    _ ≤ ∑ i ∈ keys, |probability keys after i - probability keys before i| * radius := by
      apply Finset.sum_le_sum
      intro i hi
      rw [norm_smul, Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_left (valueBound i hi) (abs_nonneg _)
    _ ≤ _ := by
      rw [← Finset.sum_mul]
      exact mul_le_mul_of_nonneg_right (row_change_sharp_bound keys before after ε nonempty errNonnegative scoreBound)
        radiusNonnegative

/-- Uniform value drift contributes additively to the sharp score-drift bound. -/
theorem score_and_value_drift {I V : Type*} [SeminormedAddCommGroup V] [NormedSpace ℝ V]
    (keys : Finset I) (before after : I → ℝ) (value valueAfter : I → V) (ε radius δ : ℝ)
    (nonempty : keys.Nonempty) (errNonnegative : 0 ≤ ε) (radiusNonnegative : 0 ≤ radius)
    (scoreBound : ∀ i ∈ keys, |after i-before i| ≤ ε)
    (valueBound : ∀ i ∈ keys, ‖value i‖ ≤ radius) (drift : ∀ i ∈ keys, ‖valueAfter i-value i‖ ≤ δ) :
    ‖(∑ i ∈ keys, probability keys after i • valueAfter i) - (∑ i ∈ keys, probability keys before i • value i)‖ ≤
      δ + 2 * sharpFactor ε * radius := by
  let near := ∑ i ∈ keys, probability keys before i • value i
  let middle := ∑ i ∈ keys, probability keys after i • value i
  let far := ∑ i ∈ keys, probability keys after i • valueAfter i
  have scores : ‖middle - near‖ ≤ 2 * sharpFactor ε * radius :=
    value_read_change_bound keys before after value ε radius nonempty errNonnegative radiusNonnegative scoreBound valueBound
  have valueDrift : ‖far - middle‖ ≤ δ := by
    dsimp only [far,middle]
    rw [← Finset.sum_sub_distrib]
    simp only [← smul_sub]
    calc
      _ ≤ ∑ i ∈ keys, ‖probability keys after i • (valueAfter i-value i)‖ := norm_sum_le _ _
      _ ≤ ∑ i ∈ keys, probability keys after i * δ := by
        apply Finset.sum_le_sum
        intro i hi
        have pos : 0 ≤ probability keys after i :=
          (div_pos (Real.exp_pos (after i)) (partition_positive keys after nonempty)).le
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg pos]
        exact mul_le_mul_of_nonneg_left (drift i hi) pos
      _ = δ := by rw [← Finset.sum_mul, probability_normalized keys after nonempty, one_mul]
  change ‖far-near‖ ≤ _
  calc
    _ = ‖(far-middle)+(middle-near)‖ := by congr 1; abel
    _ ≤ ‖far-middle‖ + ‖middle-near‖ := norm_add_le _ _
    _ ≤ _ := add_le_add valueDrift scores


/-- Cross entropy for one fixed target in a finite nonempty vocabulary. -/
noncomputable def tokenNll {I : Type*} (vocab : Finset I) (score : I → ℝ) (gold : I) : ℝ :=
  Real.log (partition vocab score) - score gold

theorem partition_shift {I : Type*} (vocab : Finset I) (score : I → ℝ) (shift : ℝ) :
    partition vocab (fun i => score i + shift) = Real.exp shift * partition vocab score := by
  simp only [partition, Real.exp_add, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  exact mul_comm _ _

theorem token_nll_shift_invariant {I : Type*} (vocab : Finset I) (score : I → ℝ)
    (nonempty : vocab.Nonempty) (gold : I) (shift : ℝ) :
    tokenNll vocab (fun i => score i + shift) gold = tokenNll vocab score gold := by
  unfold tokenNll
  rw [partition_shift, Real.log_mul (Real.exp_pos shift).ne' (partition_positive vocab score nonempty).ne',
    Real.log_exp]
  ring

/-- The error interval uses logit offsets relative to the target logit drift. -/
theorem nll_drift_interval {I : Type*} (vocab : Finset I) (before after : I → ℝ)
    (nonempty : vocab.Nonempty) (gold : I) (lower upper : ℝ)
    (range : ∀ i ∈ vocab, lower ≤ after i - before i ∧ after i - before i ≤ upper) :
    lower - (after gold - before gold) ≤ tokenNll vocab after gold - tokenNll vocab before gold ∧
    tokenNll vocab after gold - tokenNll vocab before gold ≤ upper - (after gold - before gold) := by
  have totalBounds :
      partition vocab (fun i => before i + lower) ≤ partition vocab after ∧
      partition vocab after ≤ partition vocab (fun i => before i + upper) := by
    constructor <;> (
      unfold partition
      apply Finset.sum_le_sum
      intro i hi
      apply Real.exp_le_exp.mpr
      linarith [(range i hi).1, (range i hi).2])
  have low := Real.log_le_log (partition_positive vocab _ nonempty) totalBounds.1
  have high := Real.log_le_log (partition_positive vocab _ nonempty) totalBounds.2
  rw [partition_shift, Real.log_mul (Real.exp_pos lower).ne' (partition_positive vocab before nonempty).ne',
    Real.log_exp] at low
  rw [partition_shift, Real.log_mul (Real.exp_pos upper).ne' (partition_positive vocab before nonempty).ne',
    Real.log_exp] at high
  unfold tokenNll
  constructor <;> linarith

/-- Uniform shifts cancel: only the span of logit errors matters. -/
theorem nll_drift_span_bound {I : Type*} (vocab : Finset I) (before after : I → ℝ)
    (gold : I) (inVocab : gold ∈ vocab) (lower upper : ℝ)
    (range : ∀ i ∈ vocab, lower ≤ after i - before i ∧ after i - before i ≤ upper) :
    |tokenNll vocab after gold - tokenNll vocab before gold| ≤ upper - lower := by
  have h := nll_drift_interval vocab before after ⟨gold, inVocab⟩ gold lower upper range
  have offset := range gold inVocab
  exact abs_le.mpr ⟨by linarith [h.1,offset.2], by linarith [h.2,offset.1]⟩

/-- With a larger reference margin, an argmax token survives any drift in the interval. -/
theorem argmax_stable_of_drift_span {I : Type*} (vocab : Finset I) (before after : I → ℝ)
    (winner : I) (included : winner ∈ vocab) (lower upper : ℝ)
    (range : ∀ i ∈ vocab, lower ≤ after i - before i ∧ after i - before i ≤ upper)
    (margin : ∀ i ∈ vocab, i ≠ winner → upper - lower < before winner - before i) :
    ∀ i ∈ vocab, i ≠ winner → after i < after winner := by
  intro i hi hne
  linarith [(range i hi).2,(range winner included).1,margin i hi hne]

noncomputable def perplexity {T : Type*} (steps : Finset T) (nll : T → ℝ) : ℝ :=
  Real.exp ((∑ t ∈ steps, nll t) / (steps.card : ℝ))

/-- The average token error budget bounds the perplexity ratio in both directions. -/
theorem perplexity_ratio_bound {T : Type*} (steps : Finset T) (nonempty : steps.Nonempty)
    (before after error : T → ℝ)
    (bound : ∀ t ∈ steps, |after t - before t| ≤ error t) :
    let δ := (∑ t ∈ steps, error t) / (steps.card : ℝ)
    Real.exp (-δ) ≤ perplexity steps after / perplexity steps before ∧
      perplexity steps after / perplexity steps before ≤ Real.exp δ := by
  dsimp only
  rw [perplexity, perplexity, ← Real.exp_sub, ← sub_div, ← Finset.sum_sub_distrib, ← neg_div]
  have positive : 0 < (steps.card : ℝ) := by exact_mod_cast nonempty.card_pos
  constructor <;> apply Real.exp_le_exp.mpr <;> apply (div_le_div_iff_of_pos_right positive).mpr
  · rw [← Finset.sum_neg_distrib]
    exact Finset.sum_le_sum (fun t ht => (abs_le.mp (bound t ht)).1)
  · exact Finset.sum_le_sum (fun t ht => (abs_le.mp (bound t ht)).2)


section Projection

open scoped InnerProductSpace

variable {I E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def projected (row : I → E) (bias : I → ℝ) (x : E) (i : I) : ℝ :=
  ⟪row i, x⟫_ℝ + bias i

theorem projected_margin_difference (row : I → E) (bias : I → ℝ) (x y : E) (i j : I) :
    (projected row bias y i-projected row bias y j) -
      (projected row bias x i-projected row bias x j) = ⟪row i-row j, y-x⟫_ℝ := by
  simp only [projected, inner_sub_left, inner_sub_right]
  ring

theorem projected_margin_drift (row : I → E) (bias : I → ℝ) (x y : E) (i j : I) (ε : ℝ)
    (normBound : ‖y-x‖ ≤ ε) :
    |(projected row bias y i-projected row bias y j) -
      (projected row bias x i-projected row bias x j)| ≤ ‖row i-row j‖*ε := by
  rw [projected_margin_difference]
  exact (abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left normBound (norm_nonneg _))

/-- Different competitors can use different output-row distance bounds. -/
theorem projected_argmax_stable (vocab : Finset I) (row : I → E) (bias : I → ℝ) (x y : E)
    (winner : I) (ε : ℝ) (normBound : ‖y-x‖ ≤ ε)
    (margin : ∀ i ∈ vocab, i ≠ winner →
      ‖row winner-row i‖*ε < projected row bias x winner-projected row bias x i) :
    ∀ i ∈ vocab, i ≠ winner → projected row bias y i < projected row bias y winner := by
  intro i hi different
  have drift := (abs_le.mp (projected_margin_drift row bias x y winner i ε normBound)).1
  linarith [margin i hi different]

/-- A target-centered vocabulary readout needs only distances from the target row. -/
theorem projected_nll_bound (vocab : Finset I) (row : I → E) (bias : I → ℝ)
    (x y : E) (gold : I) (member : gold ∈ vocab) (ε D : ℝ) (εnonneg : 0 ≤ ε)
    (normBound : ‖y-x‖ ≤ ε) (rows : ∀ i ∈ vocab, ‖row i-row gold‖ ≤ D) :
    |tokenNll vocab (projected row bias y) gold-tokenNll vocab (projected row bias x) gold| ≤ D*ε := by
  let before := fun i => projected row bias x i-projected row bias x gold
  let after := fun i => projected row bias y i-projected row bias y gold
  have nonempty : vocab.Nonempty := ⟨gold,member⟩
  have premise : ∀ i ∈ vocab, -(D*ε) ≤ after i-before i ∧ after i-before i ≤ D*ε := by
    intro i hi
    apply abs_le.mp
    exact (projected_margin_drift row bias x y i gold ε normBound).trans
      (mul_le_mul_of_nonneg_right (rows i hi) εnonneg)
  have h := nll_drift_interval vocab before after nonempty gold (-(D*ε)) (D*ε) premise
  have exactGold : after gold-before gold=0 := by simp [after,before]
  rw [exactGold, sub_zero, sub_zero] at h
  have shiftX : tokenNll vocab before gold=tokenNll vocab (projected row bias x) gold := by
    simpa only [before,sub_eq_add_neg] using
      token_nll_shift_invariant vocab (projected row bias x) nonempty gold (-(projected row bias x gold))
  have shiftY : tokenNll vocab after gold=tokenNll vocab (projected row bias y) gold := by
    simpa only [after,sub_eq_add_neg] using
      token_nll_shift_invariant vocab (projected row bias y) nonempty gold (-(projected row bias y gold))
  rw [shiftX,shiftY] at h
  exact abs_le.mpr h

/-- A full finite-panel perplexity certificate from checked hidden-state radii. -/
theorem projected_perplexity_bound {T : Type*} (steps : Finset T) (nonempty : steps.Nonempty)
    (vocab : Finset I) (row : I → E) (bias : I → ℝ)
    (x y : T → E) (gold : T → I) (ε D : T → ℝ)
    (member : ∀ t ∈ steps, gold t ∈ vocab) (εnonneg : ∀ t ∈ steps, 0 ≤ ε t)
    (normBound : ∀ t ∈ steps, ‖y t-x t‖ ≤ ε t)
    (rows : ∀ t ∈ steps, ∀ i ∈ vocab, ‖row i-row (gold t)‖ ≤ D t) :
    let δ := (∑ t ∈ steps, D t*ε t) / (steps.card : ℝ)
    let before := perplexity steps (fun t => tokenNll vocab (projected row bias (x t)) (gold t))
    let after := perplexity steps (fun t => tokenNll vocab (projected row bias (y t)) (gold t))
    Real.exp (-δ) ≤ after/before ∧ after/before ≤ Real.exp δ := by
  exact perplexity_ratio_bound steps nonempty _ _ (fun t => D t*ε t)
    (fun t ht => projected_nll_bound vocab row bias (x t) (y t) (gold t)
      (member t ht) (ε t) (D t) (εnonneg t ht) (normBound t ht) (rows t ht))

end Projection

end KAM.SoftmaxStability
