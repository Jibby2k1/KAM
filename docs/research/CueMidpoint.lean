import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Positive probabilities for the same target at two ends of a forecast segment.
No assumptions about how the endpoints were obtained. All sums are empirical.
-/
namespace CueMidpoint
open Finset
noncomputable section

def ratio (a b : ℝ) := (b-a)/(b+a)
def mid (a b : ℝ) := (a+b)/2
def bonus (a b : ℝ) := Real.log (mid a b / a) - Real.log (b/a)/2
def ceiling (x : ℝ) := x/(2*(1-x))

variable {a b x : ℝ}

theorem complement (ha : 0 < a) (hb : 0 < b) :
    1 - ratio a b ^ 2 = 4*a*b / (b+a)^2 := by
  have h := add_pos hb ha
  unfold ratio
  field_simp
  ring

theorem square_lt (ha : 0 < a) (hb : 0 < b) : ratio a b ^ 2 < 1 := by
  rw [← sub_pos, complement ha hb]
  exact div_pos (mul_pos (mul_pos (by norm_num) ha) hb) (pow_pos (add_pos hb ha) _)

theorem identity (ha : 0 < a) (hb : 0 < b) :
    bonus a b = - Real.log (1 - ratio a b ^ 2)/2 := by
  have hm : 0 < mid a b := half_pos (add_pos ha hb)
  have he : 1 - ratio a b ^ 2 = (b/a)/(mid a b/a)^2 := by
    rw [complement ha hb]
    unfold mid
    rw [add_comm b a]
    have hs := add_pos ha hb
    field_simp
    ring
  rw [bonus, he, Real.log_div (div_pos hb ha).ne' (pow_pos (div_pos hm ha) _).ne',
    Real.log_pow]
  push_cast
  ring

theorem slopes (ha : 0 < a) (hb : 0 < b) :
    ceiling (ratio a b ^ 2) = ((b-a)/a - (b-a)/b)/8 := by
  have h := add_pos hb ha
  rw [ceiling, complement ha hb]
  unfold ratio
  field_simp
  ring

theorem log_bounds (hx : x < 1) :
    x/2 ≤ - Real.log (1-x)/2 ∧ - Real.log (1-x)/2 ≤ ceiling x := by
  have h := sub_pos.mpr hx
  have e : ceiling x = ((1-x)⁻¹-1)/2 := by
    unfold ceiling
    field_simp
    ring
  rw [e]
  constructor
  · linarith [Real.log_le_sub_one_of_pos h]
  · linarith [Real.one_sub_inv_le_log_of_pos h]

/-- Twice the difference between the refined upper estimate for minus log
and the log term itself. Its derivative is a square. -/
def slack (x : ℝ) := (1-x)⁻¹ - (1-x) + 2 * Real.log (1-x)

theorem positive_log (hx : 0 < x) : HasDerivAt Real.log x⁻¹ x := by
  have he : HasDerivAt Real.exp x (Real.log x) := by
    simpa only [Real.exp_log hx] using Real.hasDerivAt_exp (Real.log x)
  apply HasDerivAt.of_local_left_inverse (Real.continuousAt_log hx.ne') he hx.ne'
  exact (lt_mem_nhds hx).mono (fun _ h => Real.exp_log h)

theorem slack_derivative (hx : x < 1) :
    HasDerivAt slack ((x/(1-x))^2) x := by
  have ht := sub_pos.mpr hx
  have line : HasDerivAt (fun t : ℝ => 1-t) (-1) x := (hasDerivAt_id' x).const_sub 1
  have hl := ((positive_log ht).comp x line).const_mul 2
  have hd := ((line.fun_inv ht.ne').fun_sub line).fun_add hl
  convert hd using 1
  field_simp
  ring

theorem refined_log (hx : 0 ≤ x) (h1 : x < 1) :
    4 * (- Real.log (1-x)/2) - 2 * ceiling x ≤ x := by
  have mono : MonotoneOn slack (Set.Iio 1) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Iio (1:ℝ))
      (f' := fun y => (y/(1-y))^2)
    · exact fun y hy => (slack_derivative hy).continuousAt.continuousWithinAt
    · exact fun y hy => (slack_derivative (x := y) (Set.mem_Iio.mp (interior_subset hy))).hasDerivWithinAt
    · exact fun _ _ => sq_nonneg _
  have h := mono (Set.mem_Iio.mpr zero_lt_one) (Set.mem_Iio.mpr h1) hx
  have e : 2 * ceiling x = (1-x)⁻¹-1 := by
    have hp := sub_pos.mpr h1
    unfold ceiling
    field_simp
    ring
  rw [show slack 0 = 0 by simp [slack], slack] at h
  rw [e]
  linarith

variable {I : Type*} [Fintype I]

def J (w A B : I → ℝ) :=
  (∑ i, w i * Real.log (mid (A i) (B i) / A i)) -
  (∑ i, w i * Real.log (B i / A i))/2

def second (w A B : I → ℝ) := ∑ i, w i * ratio (A i) (B i)^2

def U (w A B : I → ℝ) := ∑ i, w i * ceiling (ratio (A i) (B i)^2)

def startSlope (w A B : I → ℝ) := ∑ i, w i * ((B i-A i)/A i)
def endSlope (w A B : I → ℝ) := ∑ i, w i * ((B i-A i)/B i)

variable {w A B : I → ℝ}

theorem bonus_sum (w A B : I → ℝ) :
    J w A B = ∑ i, w i * bonus (A i) (B i) := by
  unfold J
  rw [div_eq_mul_inv _ 2, sum_mul, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by unfold bonus; ring

theorem midpoint_identity (w : I → ℝ) (ha : ∀ i, 0 < A i) (hb : ∀ i, 0 < B i) :
    J w A B = -(∑ i, w i * Real.log (1 - ratio (A i) (B i)^2))/2 := by
  rw [bonus_sum, neg_div, div_eq_mul_inv _ 2, sum_mul, ← sum_neg_distrib]
  apply sum_congr rfl
  intro i _
  rw [identity (ha i) (hb i)]
  ring

theorem slope_identity (w : I → ℝ) (ha : ∀ i, 0 < A i) (hb : ∀ i, 0 < B i) :
    U w A B = (startSlope w A B - endSlope w A B)/8 := by
  unfold U startSlope endSlope
  rw [div_eq_mul_inv _ 8, ← sum_sub_distrib, sum_mul]
  apply sum_congr rfl
  intro i _
  rw [slopes (ha i) (hb i)]
  ring

theorem bounds (hw : ∀ i, 0 ≤ w i) (ha : ∀ i, 0 < A i) (hb : ∀ i, 0 < B i) :
    second w A B / 2 ≤ J w A B ∧ J w A B ≤ U w A B := by
  rw [bonus_sum]
  unfold second U
  rw [div_eq_mul_inv _ 2, sum_mul]
  constructor
  · apply sum_le_sum
    intro i _
    rw [identity (ha i) (hb i), mul_assoc, ← div_eq_mul_inv]
    exact mul_le_mul_of_nonneg_left (log_bounds (square_lt (ha i) (hb i))).1 (hw i)
  · apply sum_le_sum
    intro i _
    rw [identity (ha i) (hb i)]
    exact mul_le_mul_of_nonneg_left (log_bounds (square_lt (ha i) (hb i))).2 (hw i)

/-- The mean square of the symmetric target changes is bracketed using
only the endpoint slopes and the two reported gains. -/
theorem second_bounds (hw : ∀ i, 0 ≤ w i) (ha : ∀ i, 0 < A i) (hb : ∀ i, 0 < B i) :
    4*J w A B - 2*U w A B ≤ second w A B ∧ second w A B ≤ 2*J w A B := by
  constructor
  · rw [bonus_sum]
    unfold U second
    rw [mul_sum, mul_sum, ← sum_sub_distrib]
    apply sum_le_sum
    intro i _
    rw [identity (ha i) (hb i), mul_left_comm (4:ℝ), mul_left_comm (2:ℝ) (w i), ← mul_sub]
    exact mul_le_mul_of_nonneg_left (refined_log (sq_nonneg _) (square_lt (ha i) (hb i))) (hw i)
  · linarith [(bounds hw ha hb).1]

/-- A control on the signed error in reconstructing the midpoint slope. -/
def artanh (r : ℝ) := (Real.log (1+r)-Real.log (1-r))/2
def signedError (r : ℝ) := 2*r - 3*artanh r + r/(1-r^2)
def allowance (r : ℝ) := r^2/(1-r^2) + Real.log (1-r^2)
def speed (r : ℝ) := 2*r^3/(1-r^2)^2

variable {r : ℝ}

theorem artanh_derivative (hr : |r| < 1) : HasDerivAt artanh (1/(1-r^2)) r := by
  obtain ⟨lo,hi⟩ := abs_lt.mp hr
  have hp : 0 < 1+r := by linarith
  have hn := sub_pos.mpr hi
  have h := hasDerivAt_id' r
  have a := (positive_log hp).comp r (h.const_add 1)
  have b := (positive_log hn).comp r (h.const_sub 1)
  convert (a.fun_sub b).div_const 2 using 1
  rw [show 1-r^2=(1+r)*(1-r) by ring]
  field_simp
  ring

theorem allowance_derivative (hr : |r| < 1) :
    HasDerivAt allowance (speed r) r := by
  have hp : 0 < 1-r^2 := by
    rw [show 1-r^2=(1+r)*(1-r) by ring]
    obtain ⟨lo,hi⟩ := abs_lt.mp hr
    exact mul_pos (by linarith) (sub_pos.mpr hi)
  have h := hasDerivAt_id' r
  have sq : HasDerivAt (fun y => y^2) (2*r) r := by
    simpa only [pow_two, one_mul, mul_one, two_mul] using h.fun_mul h
  have den := sq.const_sub 1
  have logd := (positive_log hp).comp r den
  convert (sq.fun_div den hp.ne').fun_add logd using 1
  unfold speed
  field_simp
  ring

theorem signed_derivative (hr : |r| < 1) :
    HasDerivAt signedError (r * speed r) r := by
  have hp : 0 < 1-r^2 := by
    rw [show 1-r^2=(1+r)*(1-r) by ring]
    obtain ⟨lo,hi⟩ := abs_lt.mp hr
    exact mul_pos (by linarith) (sub_pos.mpr hi)
  have h := hasDerivAt_id' r
  have sq : HasDerivAt (fun y => y^2) (2*r) r := by
    simpa only [pow_two, one_mul, mul_one, two_mul] using h.fun_mul h
  have d := (h.const_mul 2).fun_sub ((artanh_derivative hr).const_mul 3)
  convert d.fun_add (h.fun_div (sq.const_sub 1) hp.ne') using 1
  unfold speed
  field_simp
  ring

theorem increases_from_zero {f g : ℝ → ℝ}
    (hd : ∀ t, |t| < 1 → HasDerivAt f (g t) t)
    (hg : ∀ t, 0 ≤ t → t < 1 → 0 ≤ g t)
    (hr : 0 ≤ r) (hu : r < 1) : f 0 ≤ f r := by
  have small (t : ℝ) (ht : t ∈ Set.Icc 0 r) : |t| < 1 := by
    rw [abs_of_nonneg ht.1]
    exact ht.2.trans_lt hu
  have mono : MonotoneOn f (Set.Icc 0 r) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc (0:ℝ) r) (f' := g)
    · exact fun y hy => (hd y (small y hy)).continuousAt.continuousWithinAt
    · exact fun y hy => (hd y (small y (interior_subset hy))).hasDerivWithinAt
    · intro y hy
      have k : y ∈ Set.Icc 0 r := interior_subset hy
      exact hg y k.1 (k.2.trans_lt hu)
  exact mono ⟨le_rfl,hr⟩ ⟨hr,le_rfl⟩ hr

theorem error_nonnegative_side (hr : 0 ≤ r) (hu : r < 1) :
    |signedError r| ≤ allowance r := by
  have hs (t : ℝ) (ht : 0 ≤ t) : 0 ≤ speed t :=
    div_nonneg (mul_nonneg (by norm_num) (pow_nonneg ht _)) (sq_nonneg _)
  have k := increases_from_zero (f := signedError) (g := fun t => t*speed t)
    (fun _ ht => signed_derivative ht) (fun t ht _ => mul_nonneg ht (hs t ht)) hr hu
  have d := increases_from_zero (f := fun t => allowance t - signedError t)
    (g := fun t => speed t - t*speed t)
    (fun _ ht => (allowance_derivative ht).fun_sub (signed_derivative ht))
    (fun t ht h => sub_nonneg.mpr (mul_le_of_le_one_left (hs t ht) h.le)) hr hu
  have z : signedError 0 = 0 := by simp [signedError, artanh]
  rw [z] at k
  dsimp only at d
  rw [z, show allowance 0 = 0 by simp [allowance], sub_zero] at d
  rw [abs_of_nonneg k]
  exact sub_nonneg.mp d

theorem error_bound (hr : |r| < 1) : |signedError r| ≤ allowance r := by
  rcases le_total 0 r with hp | hn
  · exact error_nonnegative_side hp (abs_lt.mp hr).2
  have k := error_nonnegative_side (neg_nonneg.mpr hn) (by linarith [(abs_lt.mp hr).1])
  have odd : signedError (-r) = -signedError r := by
    simp only [signedError, artanh, neg_sq, sub_neg_eq_add, ← sub_eq_add_neg]
    ring
  have even : allowance (-r) = allowance r := by simp [allowance]
  rwa [odd, abs_neg, even] at k

#print axioms complement
#print axioms square_lt
#print axioms identity
#print axioms slopes
#print axioms log_bounds
#print axioms positive_log
#print axioms slack_derivative
#print axioms refined_log
#print axioms bonus_sum
#print axioms midpoint_identity
#print axioms slope_identity
#print axioms bounds
#print axioms second_bounds
#print axioms artanh_derivative
#print axioms allowance_derivative
#print axioms signed_derivative
#print axioms increases_from_zero
#print axioms error_nonnegative_side
#print axioms error_bound
end
end CueMidpoint
