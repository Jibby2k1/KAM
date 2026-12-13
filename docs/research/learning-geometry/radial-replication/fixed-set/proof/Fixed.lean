import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

noncomputable section
namespace FixedSet
open Finset Real

variable {V : Type*} {p q : V → ℝ} {A B : Finset V} {y : V}

def mass (p : V → ℝ) (A : Finset V) := ∑ i ∈ A, p i
def inside (p : V → ℝ) (A : Finset V) (y : V) := log (mass p A / p y)
def outside (p : V → ℝ) (A : Finset V) := -log (mass p A)
def loss (p : V → ℝ) (y : V) := -log (p y)

theorem split_loss (hp : ∀ i, 0 ≤ p i) (py : 0 < p y) (hy : y ∈ A) :
    inside p A y + outside p A = loss p y := by
  have hm : 0 < mass p A :=
    lt_of_lt_of_le py (single_le_sum (f := p) (fun i _ => hp i) hy)
  unfold inside outside loss
  rw [log_div hm.ne' py.ne']
  ring

/-- Use the same reference set in both models, then average across references. -/
def fixed (da db ra rb : ℝ) := ((da - ra) + (db - rb)) / 2
/-- Hold each model fixed, change the set, then average across models. -/
def movement (da db ra rb : ℝ) := ((da - db) + (ra - rb)) / 2

theorem decompose (da db ra rb : ℝ) :
    da - rb = fixed da db ra rb + movement da db ra rb := by
  unfold fixed movement
  ring

theorem fixed_total (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (py : 0 < p y) (qy : 0 < q y) (ha : y ∈ A) (hb : y ∈ B) :
    fixed (inside p A y) (inside p B y) (inside q A y) (inside q B y) +
    fixed (outside p A) (outside p B) (outside q A) (outside q B) =
      loss p y - loss q y := by
  unfold fixed
  linarith only [split_loss hp py ha, split_loss hp py hb,
    split_loss hq qy ha, split_loss hq qy hb]

/-- Movement depends only on the two masses under each model. -/
theorem opposite_movement (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (py : 0 < p y) (qy : 0 < q y) (ha : y ∈ A) (hb : y ∈ B) :
    movement (inside p A y) (inside p B y) (inside q A y) (inside q B y) =
    -movement (outside p A) (outside p B) (outside q A) (outside q B) := by
  unfold movement
  linarith only [split_loss hp py ha, split_loss hp py hb,
    split_loss hq qy ha, split_loss hq qy hb]

theorem reversal (da db ra rb : ℝ) (benefit : 0 < fixed da db ra rb) :
    da - rb < 0 ↔ -movement da db ra rb > |fixed da db ra rb| := by
  rw [abs_of_pos benefit, decompose]
  constructor <;> intro h <;> linarith

/-- x and z are differences measured on the two reference sets. -/
def blend (w x z : ℝ) := w * x + (1 - w) * z

/-- Relabeling models also swaps their reference sets, giving (-z, -x). -/
theorem exchange_iff_half (w : ℝ) :
    (∀ x z : ℝ, blend w (-z) (-x) = -blend w x z) ↔ w = 1 / 2 := by
  unfold blend
  constructor
  · intro h
    linarith only [h 1 0]
  · intro h x z
    rw [h]
    ring

theorem half_formula (da db ra rb : ℝ) :
    blend (1 / 2) (da - ra) (db - rb) = fixed da db ra rb := by
  unfold blend fixed
  ring

#print axioms split_loss
#print axioms decompose
#print axioms fixed_total
#print axioms opposite_movement
#print axioms reversal
#print axioms exchange_iff_half
#print axioms half_formula
end FixedSet
