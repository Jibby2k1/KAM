import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A balanced binary query selects either the first correct answer A or the
second correct answer B. The two-candidate model samples A with probability
p in the first case and q in the second. All logarithms are natural. The
results are pointwise in the pair of candidate distributions.
-/
namespace BalancedChannel
noncomputable section

def marginal (p q : ℝ) : ℝ := (p + q) / 2

def accuracy (p q : ℝ) : ℝ := (1 + p - q) / 2

def entropy (x : ℝ) : ℝ := -x * Real.log x - (1-x) * Real.log (1-x)

def information (p q : ℝ) : ℝ :=
  entropy (marginal p q) - (entropy p + entropy q) / 2

def gain (p q : ℝ) : ℝ := Real.log 2 + (Real.log p + Real.log (1-q)) / 2

/-- A KL summand with its linear terms included. These cancel on normalization. -/
def gap (x y : ℝ) : ℝ := x * (Real.log x - Real.log y) + y - x

theorem gap_nonneg {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : 0 ≤ gap x y := by
  have h := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos hy hx)) hx.le
  rw [Real.log_div hy.ne' hx.ne', mul_sub x (y/x), mul_div_cancel₀ _ hx.ne'] at h
  unfold gap
  linarith

theorem gap_eq_zero {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    gap x y = 0 ↔ x = y := by
  constructor
  · intro e
    by_contra hne
    have h := mul_lt_mul_of_pos_left
      (Real.log_lt_sub_one_of_pos (div_pos hy hx)
        (fun h => hne ((div_eq_one_iff_eq hx.ne').mp h).symm)) hx
    rw [Real.log_div hy.ne' hx.ne', mul_sub x (y/x), mul_div_cancel₀ _ hx.ne'] at h
    unfold gap at e
    linarith
  · rintro rfl
    simp [gap]

variable {p q : ℝ} (hp : 0 < p) (hP : p < 1) (hq : 0 < q) (hQ : q < 1)

/-- Divergence of the joint law of sampled answer and correctness from
the product of the two marginals. The four cells have masses p/2,
(1-p)/2, q/2, and (1-q)/2. -/
def dependence (p q : ℝ) : ℝ :=
  let m := marginal p q
  let r := accuracy p q
  gap (p/2) (m*r) + gap ((1-p)/2) ((1-m)*(1-r)) +
    gap (q/2) (m*(1-r)) + gap ((1-q)/2) ((1-m)*r)

include hp hP hq hQ in
theorem information_split :
    information p q = Real.log 2 - entropy (accuracy p q) + dependence p q := by
  have hm : 0 < marginal p q := by unfold marginal; linarith
  have hM : 0 < 1 - marginal p q := by unfold marginal; linarith
  have hr : 0 < accuracy p q := by unfold accuracy; linarith
  have hR : 0 < 1 - accuracy p q := by unfold accuracy; linarith
  unfold information entropy dependence gap
  dsimp only
  rw [Real.log_mul hm.ne' hr.ne', Real.log_mul hM.ne' hR.ne',
    Real.log_mul hm.ne' hR.ne', Real.log_mul hM.ne' hr.ne',
    Real.log_div hp.ne' (by norm_num : (2 : ℝ) ≠ 0),
    Real.log_div hq.ne' (by norm_num : (2 : ℝ) ≠ 0),
    Real.log_div (sub_pos.mpr hP).ne' (by norm_num : (2 : ℝ) ≠ 0),
    Real.log_div (sub_pos.mpr hQ).ne' (by norm_num : (2 : ℝ) ≠ 0)]
  unfold marginal accuracy
  ring

include hp hP hq hQ in
theorem dependence_nonneg :
    0 ≤ dependence p q := by
  have hm : 0 < marginal p q := by unfold marginal; linarith
  have hM : 0 < 1 - marginal p q := by unfold marginal; linarith
  have hr : 0 < accuracy p q := by unfold accuracy; linarith
  have hR : 0 < 1 - accuracy p q := by unfold accuracy; linarith
  exact add_nonneg (add_nonneg (add_nonneg
    (gap_nonneg (half_pos hp) (mul_pos hm hr))
    (gap_nonneg (half_pos (sub_pos.mpr hP)) (mul_pos hM hR)))
    (gap_nonneg (half_pos hq) (mul_pos hm hR)))
    (gap_nonneg (half_pos (sub_pos.mpr hQ)) (mul_pos hM hr))

include hp hP hq hQ in
theorem information_lower :
    Real.log 2 - entropy (accuracy p q) ≤ information p q := by
  rw [information_split hp hP hq hQ]
  exact le_add_of_nonneg_right (dependence_nonneg hp hP hq hQ)

include hp hP hq hQ in
/-- At fixed sampling accuracy, the information floor is tight precisely
for identical rows or a channel with an unbiased output marginal. -/
theorem information_exact :
    information p q = Real.log 2 - entropy (accuracy p q) ↔ p = q ∨ p + q = 1 := by
  rw [information_split hp hP hq hQ, add_eq_left]
  have hm : 0 < marginal p q := by unfold marginal; linarith
  have hM : 0 < 1 - marginal p q := by unfold marginal; linarith
  have hr : 0 < accuracy p q := by unfold accuracy; linarith
  have hR : 0 < 1 - accuracy p q := by unfold accuracy; linarith
  have a := gap_nonneg (half_pos hp) (mul_pos hm hr)
  have b := gap_nonneg (half_pos (sub_pos.mpr hP)) (mul_pos hM hR)
  have c := gap_nonneg (half_pos hq) (mul_pos hm hR)
  have d := gap_nonneg (half_pos (sub_pos.mpr hQ)) (mul_pos hM hr)
  unfold dependence
  dsimp only
  rw [add_eq_zero_iff_of_nonneg (add_nonneg (add_nonneg a b) c) d,
    add_eq_zero_iff_of_nonneg (add_nonneg a b) c,
    add_eq_zero_iff_of_nonneg a b,
    gap_eq_zero (half_pos hp) (mul_pos hm hr),
    gap_eq_zero (half_pos (sub_pos.mpr hP)) (mul_pos hM hR),
    gap_eq_zero (half_pos hq) (mul_pos hm hR),
    gap_eq_zero (half_pos (sub_pos.mpr hQ)) (mul_pos hM hr)]
  unfold marginal accuracy
  constructor
  · rintro ⟨⟨⟨h, _⟩, _⟩, _⟩
    have zero : (p-q)*(p+q-1) = 0 := by linarith
    exact (mul_eq_zero.mp zero).imp sub_eq_zero.mp sub_eq_zero.mp
  · rintro (rfl | h)
    · exact ⟨⟨⟨by ring, by ring⟩, by ring⟩, by ring⟩
    · rw [show p = 1-q by linarith]
      exact ⟨⟨⟨by ring, by ring⟩, by ring⟩, by ring⟩

/-- Relative imbalance of the two correct-answer probabilities. -/
def bias (p q : ℝ) : ℝ := (marginal p q - 1/2) / accuracy p q

include hp hQ in
theorem bias_identity : 1 - bias p q ^ 2 = p * (1-q) / accuracy p q ^ 2 := by
  have hr : 0 < accuracy p q := by unfold accuracy; linarith
  unfold bias
  field_simp [hr.ne']
  unfold accuracy marginal
  ring

include hp hQ in
theorem gain_split :
    gain p q = Real.log (2 * accuracy p q) + Real.log (1 - bias p q ^ 2) / 2 := by
  have hr : 0 < accuracy p q := by unfold accuracy; linarith
  unfold gain
  rw [bias_identity hp hQ, Real.log_mul (by norm_num : (2 : ℝ) ≠ 0) hr.ne',
    Real.log_div (mul_pos hp (sub_pos.mpr hQ)).ne' (pow_ne_zero 2 hr.ne'),
    Real.log_mul hp.ne' (sub_pos.mpr hQ).ne', Real.log_pow]
  push_cast
  ring

include hp hQ in
theorem gain_refined_upper :
    gain p q ≤ Real.log (2 * accuracy p q) - bias p q ^ 2 / 2 := by
  have hr : 0 < accuracy p q := by unfold accuracy; linarith
  have hb : 0 < 1 - bias p q ^ 2 := by
    rw [bias_identity hp hQ]
    exact div_pos (mul_pos hp (sub_pos.mpr hQ)) (pow_pos hr _)
  rw [gain_split hp hQ]
  linarith [Real.log_le_sub_one_of_pos hb]

include hp hQ in
theorem gain_upper : gain p q ≤ Real.log (2 * accuracy p q) := by
  linarith [gain_refined_upper hp hQ, sq_nonneg (bias p q)]

include hp hQ in
theorem gain_exact :
    gain p q = Real.log (2 * accuracy p q) ↔ p + q = 1 := by
  constructor
  · intro h
    have hr : 0 < accuracy p q := by unfold accuracy; linarith
    have he : bias p q = 0 := by nlinarith [gain_refined_upper hp hQ]
    unfold bias marginal at he
    have hnum := (div_eq_zero_iff.mp he).resolve_right hr.ne'
    linarith
  · intro h
    have he : bias p q = 0 := by
      unfold bias marginal
      rw [h]
      simp
    rw [gain_split hp hQ, he]
    simp

/-- Information ignores the orientation of the query. -/
theorem information_symmetric (x y : ℝ) : information x y = information y x := by
  unfold information marginal
  rw [add_comm x y, add_comm (entropy x) (entropy y)]

include hp hQ in
/-- Exact criterion to beat the balanced no-query forecast in log score. -/
theorem gain_positive : 0 < gain p q ↔ 1 < 4*p*(1-q) := by
  have pos : 0 < 4*p*(1-q) :=
    mul_pos (mul_pos (by norm_num) hp) (sub_pos.mpr hQ)
  have he : 2 * gain p q = Real.log (4*p*(1-q)) := by
    rw [Real.log_mul (mul_pos (by norm_num : (0 : ℝ) < 4) hp).ne' (sub_pos.mpr hQ).ne',
      Real.log_mul (by norm_num : (4 : ℝ) ≠ 0) hp.ne',
      show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
    unfold gain
    push_cast
    ring
  rw [← Real.log_pos_iff pos.le, ← he]
  constructor <;> intro h <;> linarith

include hp hQ in
/-- A useful log score requires correct orientation, even though the
information itself is insensitive to the direction of the mapping. -/
theorem gain_requires_orientation (hg : 0 < gain p q) : q < p := by
  have hr : 0 < accuracy p q := by unfold accuracy; linarith
  have h := (Real.log_pos_iff (mul_pos (by norm_num) hr).le).mp
    (hg.trans_le (gain_upper hp hQ))
  unfold accuracy at h
  linarith

#print axioms gap_nonneg
#print axioms gap_eq_zero
#print axioms information_split
#print axioms dependence_nonneg
#print axioms information_lower
#print axioms information_exact
#print axioms bias_identity
#print axioms gain_split
#print axioms gain_refined_upper
#print axioms gain_upper
#print axioms gain_exact
#print axioms information_symmetric
#print axioms gain_positive
#print axioms gain_requires_orientation

end
end BalancedChannel
