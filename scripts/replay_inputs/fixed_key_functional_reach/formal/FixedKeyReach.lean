import AntipodalFit
import Mathlib.Tactic.NormNum

/-! Exact observable reach for dot softmax on the fixed keys ±e₁, ±e₂. -/

namespace KAM.FixedKeyReach

open KAM.AntipodalFit

noncomputable def xMass (p : Paired (Fin 2)) : ℝ := p.plus 0 + p.minus 0

noncomputable def slack (s b : ℝ) : ℝ := 2*s - 1 + b^2

def Realizable (s b : ℝ) : Prop :=
  ∃ w : Fin 2 → ℝ, xMass (dotRow w) = s ∧ signed (dotRow w) 1 = b

theorem feature_slack_eq_product_contrast (p : Paired (Fin 2)) (hm : mass p = 1) :
    slack (xMass p) (signed p 1) =
      (signed p 0)^2 + 4*(p.plus 0*p.minus 0 - p.plus 1*p.minus 1) := by
  have hy : p.plus 1 + p.minus 1 = 1 - xMass p := by
    rw [mass, Fin.sum_univ_two] at hm
    unfold xMass
    linarith
  calc
    slack (xMass p) (signed p 1) =
      (xMass p)^2 - ((1-xMass p)^2 - (signed p 1)^2) := by unfold slack; ring
    _ = _ := by rw [← hy]; unfold xMass signed; ring

theorem positive_row_feature_domain (p : Paired (Fin 2)) (hp : Positive p) (hm : mass p = 1) :
    0 < xMass p ∧ |signed p 1| < 1-xMass p := by
  have hx := hp 0
  have hy := hp 1
  rw [mass, Fin.sum_univ_two] at hm
  unfold xMass signed
  exact ⟨add_pos hx.1 hx.2, abs_lt.mpr ⟨by linarith only [hm, hy.1], by linarith only [hm, hy.2]⟩⟩

theorem realizable_iff (s b : ℝ) :
    Realizable s b ↔ 0 < s ∧ |b| < 1-s ∧ 0 ≤ slack s b := by
  constructor
  · rintro ⟨w, rfl, rfl⟩
    have ⟨hp, hm⟩ := dot_row_positive_normalized w
    have ⟨hs, hb⟩ := positive_row_feature_domain _ hp hm
    refine ⟨hs, hb, ?_⟩
    rw [feature_slack_eq_product_contrast _ hm, dot_equal_pair_products w 0,
        dot_equal_pair_products w 1, sub_self, mul_zero, add_zero]
    exact sq_nonneg _
  · rintro ⟨hs, hb, hg⟩
    let a : ℝ := Real.sqrt (slack s b)
    have ha : 0 ≤ a := Real.sqrt_nonneg _
    have ha2 : a^2 = slack s b := Real.sq_sqrt hg
    have hgap : 0 < (1-|b|)^2 - a^2 := by
      unfold slack at ha2
      nlinarith only [ha2, sq_abs b, hb]
    have hpos : 0 < 1-|b| := by linarith
    have hab : a < 1-|b| := by
      by_contra! hn
      nlinarith only [hgap, mul_nonneg (sub_nonneg.mpr hn) (show 0 ≤ a + (1-|b|) by linarith)]
    have hf : |a|+|b| < 1 := by rw [abs_of_nonneg ha]; linarith
    let p := fitTwo a b
    have hdot := product_realizes_exact_dot p (fit_two_positive a b hf)
      (fit_two_mass a b) _ (fit_two_pair_product a b)
    refine ⟨query p, ?_, ?_⟩
    · rw [← hdot]
      change (fitTwo a b).plus 0 + (fitTwo a b).minus 0 = s
      rw [fit_two_x_block]
      unfold blockX slack at *
      linarith only [ha2]
    · rw [← hdot]
      exact (fit_two_moments a b).2

theorem target_match_iff_product_slack (p : Paired (Fin 2)) (hp : Positive p) (hm : mass p = 1) :
    Realizable (xMass p) (signed p 1) ↔
      0 ≤ (signed p 0)^2 + 4*(p.plus 0*p.minus 0 - p.plus 1*p.minus 1) := by
  have ⟨hs, hb⟩ := positive_row_feature_domain p hp hm
  rw [realizable_iff, feature_slack_eq_product_contrast p hm]
  exact ⟨fun h => h.2.2, fun h => ⟨hs, hb, h⟩⟩

theorem zero_x_signed_product_obstruction (p : Paired (Fin 2)) (hp : Positive p)
    (hm : mass p = 1) (hx : signed p 0 = 0) (hprod : p.plus 0*p.minus 0 < p.plus 1*p.minus 1) :
    ¬ Realizable (xMass p) (signed p 1) := by
  rw [target_match_iff_product_slack p hp hm, hx]
  linarith

theorem feature_l1_lower_bound {s b s' b' : ℝ}
    (hTarget : |b| ≤ 1) (hReach : Realizable s' b') :
    -slack s b ≤ 2*|s'-s| + 2*|b'-b| := by
  obtain ⟨hs', hb', hg'⟩ := (realizable_iff s' b').mp hReach
  have hc : |b'+b| ≤ 2 := (abs_add_le b' b).trans (by linarith)
  have hprod : (b'-b)*(b'+b) ≤ 2*|b'-b| := calc
    _ ≤ |(b'-b)*(b'+b)| := le_abs_self _
    _ = |b'-b| * |b'+b| := abs_mul _ _
    _ ≤ |b'-b| * 2 := mul_le_mul_of_nonneg_left hc (abs_nonneg _)
    _ = 2*|b'-b| := mul_comm _ _
  have hsle := le_abs_self (s'-s)
  unfold slack at *
  nlinarith only [hsle, hprod, hg']

theorem feature_l1_lower_bound_attained {s b : ℝ}
    (hs : 0 < s) (hb : |b| < 1-s) (hg : slack s b < 0) :
    Realizable ((1-b^2)/2) b ∧ |(1-b^2)/2 - s| + |b-b| = -slack s b/2 := by
  have hbb : |b| < 1 := by linarith
  have hg' : s < (1-b^2)/2 := by unfold slack at hg; linarith
  have hgap := sq_pos_of_pos (show 0 < 1-|b| by linarith)
  constructor
  · apply (realizable_iff _ _).mpr
    refine ⟨lt_trans hs hg', ?_, ?_⟩
    · nlinarith only [hgap, sq_abs b]
    · unfold slack
      linarith
  · rw [sub_self, abs_zero, add_zero, abs_of_pos (sub_pos.mpr hg')]
    unfold slack
    ring

/-- Signed unit coordinate of a fixed antipodal key. -/
def keyCoordinate (axis : Fin 2) (positive : Bool) (coordinate : Fin 2) : ℝ :=
  if coordinate = axis then if positive then 1 else -1 else 0

/-- Squared-distance score with M=diag(2,1) and query e₂. -/
noncomputable def radialScore (axis : Fin 2) (positive : Bool) : ℝ :=
  -(2 * (keyCoordinate axis positive 0)^2 + (1-keyCoordinate axis positive 1)^2)/2

/-- Ordinary fixed-key score for the same query e₂. -/
def axisDotScore (axis : Fin 2) (positive : Bool) : ℝ :=
  keyCoordinate axis positive 1

theorem radial_and_dot_weak_orders_agree (i j : Fin 2) (a b : Bool) :
    radialScore i a ≤ radialScore j b ↔ axisDotScore i a ≤ axisDotScore j b := by
  fin_cases i <;> fin_cases j <;> cases a <;> cases b <;>
    norm_num [radialScore, axisDotScore, keyCoordinate]

noncomputable def scoreNormalizer (f : Fin 2 → Bool → ℝ) : ℝ :=
  ∑ i, (Real.exp (f i true) + Real.exp (f i false))

noncomputable def scoreRow (f : Fin 2 → Bool → ℝ) : Paired (Fin 2) :=
  ⟨fun i => Real.exp (f i true) / scoreNormalizer f,
   fun i => Real.exp (f i false) / scoreNormalizer f⟩

theorem score_row_positive_normalized (f : Fin 2 → Bool → ℝ) :
    Positive (scoreRow f) ∧ mass (scoreRow f) = 1 := by
  have hd : 0 < scoreNormalizer f := by
    unfold scoreNormalizer
    exact Finset.sum_pos (fun i _ => add_pos (Real.exp_pos _) (Real.exp_pos _)) Finset.univ_nonempty
  refine ⟨fun i => ⟨div_pos (Real.exp_pos _) hd, div_pos (Real.exp_pos _) hd⟩, ?_⟩
  unfold mass scoreRow
  simp_rw [div_eq_mul_inv, ← add_mul]
  rw [← Finset.sum_mul]
  exact mul_inv_cancel₀ hd.ne'

theorem radial_x_signed_zero : signed (scoreRow radialScore) 0 = 0 := by
  have heq : radialScore 0 true = radialScore 0 false := by norm_num [radialScore, keyCoordinate]
  simp [signed, scoreRow, heq]

theorem radial_pair_product_ratio :
    (scoreRow radialScore).plus 0 * (scoreRow radialScore).minus 0 =
      Real.exp (-1) * ((scoreRow radialScore).plus 1 * (scoreRow radialScore).minus 1) := by
  have hxt : radialScore 0 true = -(3:ℝ)/2 := by norm_num [radialScore, keyCoordinate]
  have hxf : radialScore 0 false = -(3:ℝ)/2 := by norm_num [radialScore, keyCoordinate]
  have hyt : radialScore 1 true = 0 := by norm_num [radialScore, keyCoordinate]
  have hyf : radialScore 1 false = -2 := by norm_num [radialScore, keyCoordinate]
  simp only [scoreRow, hxt, hxf, hyt, hyf]
  have hnum : Real.exp (-(3:ℝ)/2) * Real.exp (-(3:ℝ)/2) =
      Real.exp (-1) * (Real.exp 0 * Real.exp (-2)) := by
    rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]
    congr 1
    ring
  rw [div_mul_div_comm, div_mul_div_comm, ← mul_div_assoc, hnum]

theorem radial_features_outside_fixed_dot :
    ¬ Realizable (xMass (scoreRow radialScore)) (signed (scoreRow radialScore) 1) := by
  have ⟨hp, hm⟩ := score_row_positive_normalized radialScore
  apply zero_x_signed_product_obstruction _ hp hm radial_x_signed_zero
  rw [radial_pair_product_ratio]
  have he : Real.exp (-1) < 1 := by rw [← Real.exp_zero]; exact Real.exp_lt_exp.mpr (by norm_num)
  exact mul_lt_of_lt_one_left (mul_pos (hp 1).1 (hp 1).2) he

end KAM.FixedKeyReach
