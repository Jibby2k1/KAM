import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

noncomputable section
namespace RankSlack
open Finset Real
open scoped Classical
variable {V : Type*} [Fintype V]

def head (p : V → ℝ) (A : Finset V) := ∑ i ∈ A, p i
def tailMass (p : V → ℝ) (A : Finset V) := ∑ i ∈ Aᶜ, p i
def excess (p : V → ℝ) (A : Finset V) (y : V) := ∑ i ∈ A, (p i - p y)

structure Law (p : V → ℝ) : Prop where
  nn : ∀ i, 0 ≤ p i
  unit : ∑ i, p i = 1

variable {p q : V → ℝ} {A : Finset V} {y : V}

theorem partition (hp : Law p) (A : Finset V) :
    head p A + tailMass p A = 1 :=
  (sum_add_sum_compl A p).trans hp.unit

omit [Fintype V] in
theorem mass_split (p : V → ℝ) (A : Finset V) (y : V) :
    head p A = (A.card : ℝ) * p y + excess p A y := by
  simp only [head, excess, sum_sub_distrib, sum_const, nsmul_eq_mul]
  ring

theorem missing_mass (hp : Law p) (A : Finset V) (y : V) :
    1 - (A.card : ℝ) * p y = tailMass p A + excess p A y := by
  linarith only [partition hp A, mass_split p A y]

theorem nonnegative (hp : Law p) (hle : ∀ i ∈ A, p y ≤ p i) :
    0 ≤ tailMass p A ∧ 0 ≤ excess p A y :=
  ⟨sum_nonneg (fun i _ => hp.nn i),
   sum_nonneg (fun i hi => sub_nonneg.mpr (hle i hi))⟩

omit [Fintype V] in
theorem positive (hy : y ∈ A) (hypos : 0 < p y) (hle : ∀ i ∈ A, p y ≤ p i) :
    0 < (A.card : ℝ) * p y ∧ (A.card : ℝ) * p y ≤ head p A := by
  refine ⟨mul_pos (Nat.cast_pos.mpr (card_pos.mpr ⟨y,hy⟩)) hypos, ?_⟩
  rw [mass_split p A y]
  exact le_add_of_nonneg_right (sum_nonneg (fun i hi => sub_nonneg.mpr (hle i hi)))

def outside (p : V → ℝ) (A : Finset V) := -log (head p A)
def withinHead (p : V → ℝ) (A : Finset V) (y : V) :=
  log (head p A / (A.card * p y))

omit [Fintype V] in
theorem split_loss (hy : y ∈ A) (hypos : 0 < p y) (hle : ∀ i ∈ A, p y ≤ p i) :
    -log (p y) = log (A.card : ℝ) + outside p A + withinHead p A y := by
  obtain ⟨hr, hh⟩ := positive hy hypos hle
  have hc : (0 : ℝ) < A.card := Nat.cast_pos.mpr (card_pos.mpr ⟨y,hy⟩)
  unfold outside withinHead
  rw [log_div (hr.trans_le hh).ne' hr.ne', log_mul hc.ne' hypos.ne']
  ring

theorem slack_nonnegative (hp : Law p) (hy : y ∈ A) (hypos : 0 < p y)
    (hle : ∀ i ∈ A, p y ≤ p i) :
    0 ≤ outside p A ∧ 0 ≤ withinHead p A y := by
  obtain ⟨hr, hh⟩ := positive hy hypos hle
  have hu : head p A ≤ 1 := by
    linarith only [partition hp A, (nonnegative hp hle).1]
  exact ⟨neg_nonneg.mpr (Real.log_nonpos (hr.trans_le hh).le hu),
    Real.log_nonneg ((one_le_div hr).mpr hh)⟩

theorem outside_decreases (hp : Law p) (hq : Law q)
    (ht : 0 < head p A) (tilt : ∀ i ∈ A, ∀ j ∈ Aᶜ, p i * q j ≤ q i * p j) :
    outside q A ≤ outside p A := by
  have step : head p A * tailMass q A ≤ head q A * tailMass p A := by
    unfold head tailMass
    rw [sum_mul, sum_mul]
    apply sum_le_sum
    intro i hi
    rw [mul_sum, mul_sum]
    exact sum_le_sum (tilt i hi)
  rw [show tailMass p A = 1 - head p A by linarith only [partition hp A],
      show tailMass q A = 1 - head q A by linarith only [partition hq A]] at step
  have h : head p A ≤ head q A := by linarith only [step]
  exact neg_le_neg (log_le_log ht h)

omit [Fintype V] in
theorem within_increases (hy : y ∈ A) (hpos : 0 < p y) (hqpos : 0 < q y)
    (hle : ∀ i ∈ A, p y ≤ p i) (tilt : ∀ i ∈ A, p i * q y ≤ q i * p y) :
    withinHead p A y ≤ withinHead q A y := by
  obtain ⟨hr, hh⟩ := positive hy hpos hle
  have hc : (0 : ℝ) < A.card := Nat.cast_pos.mpr (card_pos.mpr ⟨y,hy⟩)
  have h : head p A * q y ≤ head q A * p y := by
    unfold head
    rw [sum_mul, sum_mul]
    exact sum_le_sum tilt
  apply Real.log_le_log (div_pos (hr.trans_le hh) hr)
  rw [div_le_div_iff₀ hr (mul_pos hc hqpos)]
  simpa only [mul_left_comm, mul_assoc, mul_comm] using mul_le_mul_of_nonneg_left h hc.le

omit [Fintype V] in
theorem exp_tilt (z : V → ℝ) {i j : V} (h : z j ≤ z i)
    {a b : ℝ} (hab : a ≤ b) (c d : ℝ) :
    exp (a * z i - c) * exp (b * z j - d) ≤ exp (b * z i - d) * exp (a * z j - c) := by
  rw [← Real.exp_add, ← Real.exp_add, Real.exp_le_exp]
  linarith only [mul_nonneg (sub_nonneg.mpr hab) (sub_nonneg.mpr h)]

theorem slack_formula (hp : Law p) (hy : y ∈ A) (hypos : 0 < p y)
    (hle : ∀ i ∈ A, p y ≤ p i) :
    -log (p y) - log (A.card : ℝ) =
      -log (1 - tailMass p A) + log (1 + excess p A y / (A.card * p y)) := by
  have hu : 1 - tailMass p A = head p A := by linarith only [partition hp A]
  have hv : head p A / (A.card * p y) = 1 + excess p A y / (A.card * p y) := by
    rw [mass_split p A y, add_div, div_self (positive hy hypos hle).1.ne']
  rw [split_loss hy hypos hle, hu]
  unfold outside withinHead
  rw [hv]
  ring

end RankSlack
#print axioms RankSlack.slack_formula
#print axioms RankSlack.partition
#print axioms RankSlack.mass_split
#print axioms RankSlack.missing_mass
#print axioms RankSlack.nonnegative
#print axioms RankSlack.positive
#print axioms RankSlack.split_loss
#print axioms RankSlack.slack_nonnegative
#print axioms RankSlack.outside_decreases
#print axioms RankSlack.within_increases
#print axioms RankSlack.exp_tilt
