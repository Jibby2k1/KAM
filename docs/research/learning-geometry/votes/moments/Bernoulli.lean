import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Gain

def soft (z : ℝ) := Real.log (1 + Real.exp z)
def prob (z : ℝ) := Real.exp z / (1 + Real.exp z)
def ce (q p : ℝ) := -(q * Real.log p + (1 - q) * Real.log (1 - p))
def kl (q p : ℝ) :=
  q * Real.log (q / p) + (1 - q) * Real.log ((1 - q) / (1 - p))

theorem interior (z : ℝ) : 0 < prob z ∧ prob z < 1 := by
  have hp := Real.exp_pos z
  have hd : 0 < 1 + Real.exp z := by linarith
  exact ⟨div_pos hp hd, (div_lt_one hd).mpr (by linarith)⟩

theorem prob_injective : Function.Injective prob := by
  intro a b h
  have ha : 0 < 1 + Real.exp a := by linarith [Real.exp_pos a]
  have hb : 0 < 1 + Real.exp b := by linarith [Real.exp_pos b]
  have he := (div_eq_div_iff ha.ne' hb.ne').mp h
  exact Real.exp_injective (by linarith)

theorem ce_formula (q z : ℝ) : ce q (prob z) = soft z - q * z := by
  have hd : 0 < 1 + Real.exp z := by linarith [Real.exp_pos z]
  have hc : 1 - prob z = 1 / (1 + Real.exp z) := by
    unfold prob
    field_simp
    ring
  unfold ce
  rw [hc, prob, Real.log_div (Real.exp_pos _).ne' hd.ne', Real.log_exp,
    Real.log_div one_ne_zero hd.ne', Real.log_one, soft]
  ring

/-- Zero mass contributes zero, including when a target is a hard label. -/
theorem log_term (q : ℝ) {p : ℝ} (hp : 0 < p) :
    q * Real.log (q / p) = q * (Real.log q - Real.log p) := by
  by_cases h : q = 0
  · simp [h]
  rw [Real.log_div h hp.ne']

theorem kl_ce (q : ℝ) {p : ℝ} (hp : 0 < p) (hu : p < 1) :
    kl q p = ce q p - ce q q := by
  rw [kl, log_term q hp, log_term (1 - q) (sub_pos.mpr hu)]
  unfold ce
  ring

theorem term_strict {q p : ℝ} (hq : 0 ≤ q) (hp : 0 < p) (hne : q ≠ p) :
    q - p < q * Real.log (q / p) := by
  rcases hq.eq_or_lt with h | h
  · rw [← h, zero_mul]
    linarith
  have hs := Real.log_lt_sub_one_of_pos (div_pos hp h)
    (mt (div_eq_one_iff_eq h.ne').mp (Ne.symm hne))
  have ht := mul_lt_mul_of_pos_left hs h
  rw [Real.log_div hp.ne' h.ne', mul_sub q (p / q), mul_div_cancel₀ _ h.ne'] at ht
  rw [Real.log_div h.ne' hp.ne']
  linarith

theorem kl_strict {q p : ℝ} (hq : 0 ≤ q) (hv : q ≤ 1) (hp : 0 < p) (hu : p < 1)
    (hne : q ≠ p) : 0 < kl q p := by
  have ht := term_strict hq hp hne
  have hc := term_strict (sub_nonneg.mpr hv) (sub_pos.mpr hu)
    (show 1 - q ≠ 1 - p by intro h; apply hne; linarith)
  unfold kl
  linarith

theorem kl_nonnegative {q p : ℝ} (hq : 0 ≤ q) (hv : q ≤ 1) (hp : 0 < p) (hu : p < 1) :
    0 ≤ kl q p := by
  by_cases h : q = p
  · rw [h, kl_ce _ hp hu, sub_self]
  exact (kl_strict hq hv hp hu h).le

theorem kl_zero {q p : ℝ} (hq : 0 ≤ q) (hv : q ≤ 1) (hp : 0 < p) (hu : p < 1) :
    kl q p = 0 ↔ q = p := by
  constructor
  · intro h
    by_contra hne
    exact (kl_strict hq hv hp hu hne).ne' h
  · intro h
    rw [h, kl_ce _ hp hu, sub_self]

theorem soft_derivative (z : ℝ) : HasDerivAt soft (prob z) z := by
  have hd : 0 < 1 + Real.exp z := by linarith [Real.exp_pos z]
  exact ((Real.hasDerivAt_exp z).const_add (1 : ℝ)).log hd.ne'

theorem prob_derivative (z : ℝ) :
    HasDerivAt prob (prob z * (1 - prob z)) z := by
  have hd : 0 < 1 + Real.exp z := by linarith [Real.exp_pos z]
  have h := (Real.hasDerivAt_exp z).fun_div ((Real.hasDerivAt_exp z).const_add 1) hd.ne'
  convert h using 1
  unfold prob
  field_simp

theorem curvature_bound (z : ℝ) :
    0 < prob z * (1 - prob z) ∧ prob z * (1 - prob z) ≤ 1 / 4 := by
  obtain ⟨hp, hu⟩ := interior z
  exact ⟨mul_pos hp (sub_pos.mpr hu), by linarith [sq_nonneg (prob z - 1 / 2)]⟩

#print axioms interior
#print axioms prob_injective
#print axioms ce_formula
#print axioms log_term
#print axioms kl_ce
#print axioms term_strict
#print axioms kl_strict
#print axioms kl_nonnegative
#print axioms kl_zero
#print axioms soft_derivative
#print axioms prob_derivative
#print axioms curvature_bound

end Gain
