import Blend

/-! A prefix policy uses the same weight for every possible next token in a cell. -/
namespace Gate
open Blend
noncomputable section
variable {p c a h r η : ℝ}

/-- Along a feasible displacement h, the reverse tangent supplies a lower gain bound. -/
theorem token_bound (hp : 0 < p) (hc : 0 < c) (ha : a ∈ unit) (hb : a+h ∈ unit)
    (hr : 0 < r) (ma : r ≤ mass p c a) (mb : r ≤ mass p c (a+h))
    (diff : |c-p| ≤ 1) :
    -h*Blend.slope p c a - h^2/r^2 ≤ loss p c a - loss p c (a+h) := by
  have x := hr.trans_le ma
  have y := hr.trans_le mb
  have eq : h*Blend.slope p c (a+h) - h*Blend.slope p c a =
      h^2*((c-p)^2/(mass p c a*mass p c (a+h))) := by
    unfold Blend.slope
    field_simp
    unfold mass
    ring
  have hh : (c-p)^2 ≤ (1:ℝ) := by
    have e := abs_le.mp diff
    nlinarith [mul_nonneg (sub_nonneg.mpr e.2) (sub_nonneg.mpr e.1)]
  have hh' : r^2 ≤ mass p c a * mass p c (a+h) := by
    rw [sq]
    exact mul_le_mul ma mb hr.le x.le
  have t := div_le_div₀ (by norm_num : (0:ℝ) ≤ 1) hh (sq_pos_of_pos hr) hh'
  have z := mul_le_mul_of_nonneg_left t (sq_nonneg h)
  rw [← mul_div_assoc _ 1, mul_one] at z
  linarith [tangent hp hc hb ha]

variable {I J : Type*} [Fintype I] [Fintype J]

structure Safe (P : Panel I) (a h r : ℝ) : Prop where
  feasible : a+h ∈ unit
  before : ∀ i, r ≤ mass (P.neural i) (P.reference i) a
  after : ∀ i, r ≤ mass (P.neural i) (P.reference i) (a+h)
  diff : ∀ i, |P.reference i - P.neural i| ≤ 1

theorem conditional_bound (P : Panel I) (ha : a ∈ unit) (hr : 0 < r)
    (safe : Safe P a h r) :
    -h*derivAt P a - h^2/r^2 ≤ risk P a - risk P (a+h) := by
  calc
    _ = ∑ i, P.weight i * (-h*Blend.slope (P.neural i) (P.reference i) a - h^2/r^2) := by
      unfold derivAt
      simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, P.norm, one_mul]
      rw [Finset.mul_sum]
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ ≤ _ := by
      unfold risk
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_le_sum
      intro i _
      rw [← mul_sub]
      exact mul_le_mul_of_nonneg_left
        (token_bound (P.hp i) (P.hc i) ha safe.feasible hr (safe.before i)
          (safe.after i) (safe.diff i)) (P.hw i)

theorem step_bound (P : Panel I) (ha : a ∈ unit) (hr : 0 < r)
    (he : 0 ≤ η) (hs : 2*η ≤ r^2) (z : ℝ) (safe : Safe P a (-η*z) r) :
    η/2*((derivAt P a)^2-(derivAt P a-z)^2) ≤ risk P a - risk P (a+ -η*z) := by
  apply le_trans _ (conditional_bound P ha hr safe)
  have q : (-η*z)^2/r^2 ≤ η/2*z^2 := by
    rw [div_le_iff₀ (sq_pos_of_pos hr)]
    nlinarith [mul_le_mul_of_nonneg_left hs (mul_nonneg he (sq_nonneg z))]
  linarith

def avg (w f : J → ℝ) := ∑ j, w j * f j

theorem predictive_bound (P : J → Panel I) (w z : J → ℝ) (hw : ∀ j, 0 ≤ w j)
    (ha : a ∈ unit) (hr : 0 < r) (he : 0 ≤ η) (hs : 2*η ≤ r^2)
    (safe : ∀ j, Safe (P j) a (-η*z j) r) :
    η/2*(avg w (fun j => (derivAt (P j) a)^2) -
      avg w (fun j => (derivAt (P j) a-z j)^2)) ≤
    avg w (fun j => risk (P j) a) - avg w (fun j => risk (P j) (a+ -η*z j)) := by
  unfold avg
  rw [← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_le_sum
  intro j _
  rw [← mul_sub, ← mul_sub, mul_left_comm]
  exact mul_le_mul_of_nonneg_left (step_bound _ ha hr he hs _ (safe j)) (hw j)

theorem scalar_minimum (P : J → Panel I) (w : J → ℝ) (hw : ∀ j, 0 ≤ w j)
    (ha : a ∈ unit) (zero : avg w (fun j => derivAt (P j) a) = 0)
    (x : ℝ) (hx : x ∈ unit) :
    avg w (fun j => risk (P j) a) ≤ avg w (fun j => risk (P j) x) := by
  have h := Finset.sum_le_sum (s := Finset.univ) (fun j _ =>
    mul_le_mul_of_nonneg_left (supports_risk (P j) a ha x hx) (hw j))
  unfold avg at *
  simp only [mul_add, ← mul_assoc, Finset.sum_add_distrib, ← Finset.sum_mul,
    zero, zero_mul, add_zero] at h
  exact h

theorem beats_fixed (P : J → Panel I) (w z : J → ℝ) (hw : ∀ j, 0 ≤ w j)
    (ha : a ∈ unit) (hr : 0 < r) (he : 0 < η) (hs : 2*η ≤ r^2)
    (safe : ∀ j, Safe (P j) a (-η*z j) r)
    (zero : avg w (fun j => derivAt (P j) a) = 0)
    (skill : avg w (fun j => (derivAt (P j) a-z j)^2) <
      avg w (fun j => (derivAt (P j) a)^2)) (x : ℝ) (hx : x ∈ unit) :
    avg w (fun j => risk (P j) (a+ -η*z j)) < avg w (fun j => risk (P j) x) :=
  lt_of_lt_of_le (sub_pos.mp (lt_of_lt_of_le (mul_pos (half_pos he) (sub_pos.mpr skill))
    (predictive_bound P w z hw ha hr he.le hs safe))) (scalar_minimum P w hw ha zero x hx)

/-- Two prefix classes with deterministic outcomes. Only the observed token is tabulated. -/
def demo (j : Bool) : Panel Unit where
  neural _ := if j then 3/4 else 1/4
  reference _ := if j then 1/4 else 3/4
  weight _ := 1
  hp _ := by cases j <;> norm_num
  hc _ := by cases j <;> norm_num
  hw _ := zero_le_one
  norm := by simp

def signal (j : Bool) : ℝ := if j then -1 else 1

theorem opposite (j : Bool) : derivAt (demo j) (1/2) = signal j ∧ signal j ≠ 0 := by
  cases j <;> norm_num [derivAt, demo, signal, Blend.slope, mass]

theorem cancellation : avg (fun _ => 1/2) (fun j => derivAt (demo j) (1/2)) = 0 := by
  simp only [avg, fun j => (opposite j).1]
  norm_num [signal]

theorem demo_optimum (x : ℝ) (hx : x ∈ unit) :
    avg (fun _ => 1/2) (fun j => risk (demo j) (1/2)) ≤
    avg (fun _ => 1/2) (fun j => risk (demo j) x) :=
  scalar_minimum demo _ (by intro j; norm_num) (by norm_num [unit]) cancellation x hx

theorem demo_gain :
    1/64 ≤ avg (fun _ => 1/2) (fun j => risk (demo j) (1/2)) -
      avg (fun _ => 1/2) (fun j => risk (demo j) (1/2+ -(1/32)*signal j)) := by
  have safe : ∀ j, Safe (demo j) (1/2) (-(1/32)*signal j) (1/4) := by
    intro j
    cases j <;> constructor <;> norm_num [unit, demo, mass, signal, abs_div]
  have h := predictive_bound demo (fun _ => 1/2) signal (by intro j; norm_num)
    (by norm_num [unit]) (by norm_num) (by norm_num) (by norm_num) safe
  apply le_trans _ h
  simp only [avg, fun j => (opposite j).1]
  norm_num [signal]

end
end Gate
#print axioms Gate.token_bound
#print axioms Gate.conditional_bound
#print axioms Gate.step_bound
#print axioms Gate.predictive_bound
#print axioms Gate.scalar_minimum
#print axioms Gate.beats_fixed
#print axioms Gate.opposite
#print axioms Gate.cancellation
#print axioms Gate.demo_optimum
#print axioms Gate.demo_gain
