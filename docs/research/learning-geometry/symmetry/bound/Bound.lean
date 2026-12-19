import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Exact real bounds for a finite collection of independently weighted logit directions. -/
noncomputable section
namespace Bound
open Real Finset
variable {I E : Type}

def allowed (g : E → ℝ) := ∀ e, |g e| ≤ 1
def choose (z : ℝ) : ℝ := if z < 0 then -1 else if 0 < z then 1 else 0

theorem choose_bound (z : ℝ) : |choose z| ≤ 1 := by
  unfold choose
  split
  · simp
  · split <;> simp

theorem choose_exact (z : ℝ) : choose z * z = |z| := by
  rcases lt_trichotomy z 0 with h | h | h
  · simp [choose, h, abs_of_neg h]
  · simp [h]
  · simp [choose, h, not_lt.mpr h.le, abs_of_pos h]

variable [Fintype I] [Fintype E]
def edit (A : E → I → ℝ) (g : E → ℝ) (i : I) := ∑ e, g e * A e i
def align (y : I) (q x : I → ℝ) := x y - ∑ i, q i * x i
def support (y : I) (q : I → ℝ) (A : E → I → ℝ) := ∑ e, |align y q (A e)|
def signs (y : I) (q : I → ℝ) (A : E → I → ℝ) (e : E) := choose (align y q (A e))

omit [Fintype E] in
theorem signs_allowed (y : I) (q : I → ℝ) (A : E → I → ℝ) :
    allowed (signs y q A) := fun _ => choose_bound _

theorem expand (y : I) (q : I → ℝ) (A : E → I → ℝ) (g : E → ℝ) :
    align y q (edit A g) = ∑ e, g e * align y q (A e) := by
  simp only [align, edit, mul_sub, mul_sum, sum_sub_distrib]
  rw [sum_comm (s := (univ : Finset I)) (t := (univ : Finset E))]
  simp only [mul_left_comm (g _) (q _)]

theorem upper (y : I) (q : I → ℝ) (A : E → I → ℝ) {g : E → ℝ} (h : allowed g) :
    align y q (edit A g) ≤ support y q A := by
  rw [expand]
  apply sum_le_sum
  intro e _
  refine (le_abs_self _).trans ?_
  rw [abs_mul]
  exact (mul_le_mul_of_nonneg_right (h e) (abs_nonneg _)).trans (le_of_eq (one_mul _))

theorem attained (y : I) (q : I → ℝ) (A : E → I → ℝ) :
    align y q (edit A (signs y q A)) = support y q A := by
  simp only [expand, signs, choose_exact, support]

structure Forecast (I : Type) [Fintype I] where
  p : I → ℝ
  pos : ∀ i, 0 < p i
  mass : ∑ i, p i = 1

def partition (P : Forecast I) (x : I → ℝ) := ∑ i, P.p i * exp (x i)
def gain (P : Forecast I) (x : I → ℝ) (i : I) := x i - log (partition P x)
def tilt (P : Forecast I) (x : I → ℝ) (i : I) := P.p i * exp (gain P x i)

theorem log_gain (P : Forecast I) (x : I → ℝ) (i : I) :
    log (tilt P x i) - log (P.p i) = gain P x i := by
  rw [tilt, log_mul (P.pos i).ne' (exp_pos _).ne', log_exp]
  ring

theorem partition_pos [Nonempty I] (P : Forecast I) (x : I → ℝ) :
    0 < partition P x :=
  sum_pos (fun i _ => mul_pos (P.pos i) (exp_pos _)) univ_nonempty

theorem normalized [Nonempty I] (P : Forecast I) (x : I → ℝ) :
    ∑ i, tilt P x i = 1 := by
  simp only [tilt, gain, exp_sub, exp_log (partition_pos P x), div_eq_mul_inv,
    ← mul_assoc, ← sum_mul]
  exact mul_inv_cancel₀ (partition_pos P x).ne'

theorem shifted (P : Forecast I) (x z : I → ℝ) (i : I) :
    tilt P x i * exp (gain P z i - gain P x i) = tilt P z i := by
  rw [tilt, tilt, mul_assoc, ← exp_add, add_sub_cancel]

theorem gap_nonpos [Nonempty I] (P : Forecast I) (x z : I → ℝ) :
    ∑ i, tilt P x i * (gain P z i - gain P x i) ≤ 0 := by
  have h : ∑ i, tilt P x i * ((gain P z i - gain P x i) + 1) ≤ ∑ i, tilt P z i := by
    apply sum_le_sum
    intro i _
    rw [← shifted P x z i]
    exact mul_le_mul_of_nonneg_left (add_one_le_exp _) (mul_pos (P.pos i) (exp_pos _)).le
  simp only [mul_add, mul_one, sum_add_distrib, normalized] at h
  linarith

theorem tangent (P : Forecast I) (y : I) (x z : I → ℝ) :
    gain P z y ≤ gain P x y + align y (tilt P x) z - align y (tilt P x) x := by
  letI : Nonempty I := ⟨y⟩
  have h := gap_nonpos P x z
  simp only [gain, mul_sub, sum_sub_distrib, ← sum_mul, normalized, one_mul] at h
  unfold gain align
  linarith

theorem ceiling (P : Forecast I) (y : I) (A : E → I → ℝ) (x : I → ℝ)
    {g : E → ℝ} (h : allowed g) :
    gain P (edit A g) y ≤ gain P x y + support y (tilt P x) A - align y (tilt P x) x := by
  apply (tangent P y x (edit A g)).trans
  have hu := upper y (tilt P x) A h
  linarith

theorem initial (P : Forecast I) (y : I) (A : E → I → ℝ)
    {g : E → ℝ} (h : allowed g) :
    gain P (edit A g) y ≤ support y P.p A := by
  have z : partition P (fun _ => 0) = 1 := by simp [partition, P.mass]
  have u : tilt P (fun _ => 0) = P.p := by funext i; simp [tilt, gain, z]
  have v := ceiling P y A (fun _ => 0) h
  rw [u] at v
  simpa [gain, z, align] using v
theorem tight_at_alignment_maximum (P : Forecast I) (y : I) (A : E → I → ℝ) (x : I → ℝ)
    (stationary : align y (tilt P x) x = support y (tilt P x) A)
    {g : E → ℝ} (h : allowed g) :
    gain P (edit A g) y ≤ gain P x y := by
  have v := ceiling P y A x h
  rw [stationary, add_sub_cancel_right] at v
  exact v

def divergence (P : Forecast I) (x : I → ℝ) :=
  ∑ i, P.p i * (log (P.p i) - log (tilt P x i))

theorem decomposition (P : Forecast I) (x : I → ℝ) (y : I) :
    gain P x y = align y P.p x - divergence P x := by
  have neg (i : I) : log (P.p i) - log (tilt P x i) = -(gain P x i) := by
    rw [← log_gain P x i, neg_sub]
  simp only [divergence, neg, mul_neg, sum_neg_distrib, gain, mul_sub,
    sum_sub_distrib, ← sum_mul, P.mass, one_mul, align]
  ring

theorem divergence_nonneg (P : Forecast I) (x : I → ℝ) (y : I) :
    0 ≤ divergence P x := by
  have h := tangent P y (fun _ => 0) x
  have z : partition P (fun _ => 0) = 1 := by simp [partition, P.mass]
  have u : tilt P (fun _ => 0) = P.p := by funext i; simp [tilt, gain, z]
  have v : gain P (fun _ => 0) y = 0 := by simp [gain, z]
  rw [u, v, decomposition P x y] at h
  have a : align y P.p (fun _ => 0) = 0 := by simp [align]
  rw [a] at h
  linarith

/- Each pair e may have its own probability distribution on reference slots j.
   The directions A already contain the scale of the outer average. -/
variable {J : Type} [Fintype J]

structure Weights (E J : Type) [Fintype J] where
  w : E → J → ℝ
  nonneg : ∀ e j, 0 ≤ w e j
  mass : ∀ e, ∑ j, w e j = 1

def probabilities (p : E → J → ℝ) := ∀ e j, 0 ≤ p e j ∧ p e j ≤ 1
def effective (w : Weights E J) (p : E → J → ℝ) (e : E) :=
  ∑ j, w.w e j * (2 * p e j - 1)
def assignment (A : E → I → ℝ) (w : Weights E J) (p : E → J → ℝ) (i : I) :=
  ∑ e, ∑ j, w.w e j * (p e j - 1 / 2) * (2 * A e i)

omit [Fintype E] in
theorem effective_allowed (w : Weights E J) {p : E → J → ℝ} (h : probabilities p) :
    allowed (effective w p) := by
  intro e
  unfold effective
  apply abs_le.mpr
  constructor
  · calc
      -(1 : ℝ) = ∑ j, -(w.w e j) := by rw [sum_neg_distrib, w.mass]
      _ ≤ _ := by
        apply sum_le_sum
        intro j _
        rw [← mul_neg_one (w.w e j)]
        exact mul_le_mul_of_nonneg_left (by linarith [(h e j).1]) (w.nonneg e j)
  · calc
      _ ≤ ∑ j, w.w e j := by
        apply sum_le_sum
        intro j _
        exact (mul_le_mul_of_nonneg_left (show 2 * p e j - 1 ≤ 1 by
          linarith [(h e j).2]) (w.nonneg e j)).trans (le_of_eq (mul_one _))
      _ = 1 := w.mass e

omit [Fintype E] in
theorem realize (w : Weights E J) {g : E → ℝ} (h : allowed g) :
    ∃ p : E → J → ℝ, probabilities p ∧ effective w p = g := by
  refine ⟨fun e _ => (g e + 1) / 2, ?_, ?_⟩
  · intro e _
    have hx := abs_le.mp (h e)
    constructor <;> linarith
  · funext e
    unfold effective
    rw [← sum_mul, w.mass]
    ring

omit [Fintype I] in
theorem assignment_edit (A : E → I → ℝ) (w : Weights E J) (p : E → J → ℝ) :
    assignment A w p = edit A (effective w p) := by
  funext i
  simp only [assignment, edit, effective, sum_mul]
  apply sum_congr rfl
  intro e _
  apply sum_congr rfl
  intro j _
  ring

theorem assignment_ceiling (P : Forecast I) (y : I) (A : E → I → ℝ) (x : I → ℝ)
    (w : Weights E J) {p : E → J → ℝ} (h : probabilities p) :
    gain P (assignment A w p) y ≤
      gain P x y + support y (tilt P x) A - align y (tilt P x) x := by
  rw [assignment_edit]
  exact ceiling P y A x (effective_allowed w h)

#print axioms choose_bound
#print axioms choose_exact
#print axioms signs_allowed
#print axioms expand
#print axioms upper
#print axioms attained
#print axioms log_gain
#print axioms partition_pos
#print axioms normalized
#print axioms shifted
#print axioms gap_nonpos
#print axioms tangent
#print axioms ceiling
#print axioms initial
#print axioms tight_at_alignment_maximum
#print axioms decomposition
#print axioms divergence_nonneg
#print axioms effective_allowed
#print axioms realize
#print axioms assignment_edit
#print axioms assignment_ceiling
end Bound
