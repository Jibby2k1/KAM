import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace Collision

def sign (a : Bool) : ℝ := if a then 1 else -1
def label (y : Bool) : ℝ := if y then 1 else 0
def residual (y : Bool) := label y - 1/2
def prob (δ : ℝ) (a b : Bool) := 1/2 + δ * sign a * sign b
def conditional (δ : ℝ) (a b y : Bool) := if y then prob δ a b else 1 - prob δ a b

abbrev Table := Bool → Bool → Bool → ℝ
def joint (δ : ℝ) (a b y : Bool) := (1/4) * conditional δ a b y
def massAB (p : Table) (a b : Bool) := p a b false + p a b true
def massY (p : Table) (y : Bool) := p false false y + p false true y +
  p true false y + p true true y
def total (p : Table) := massY p false + massY p true
def independent (p : Table) (a b y : Bool) := massAB p a b * massY p y
def moment (δ : ℝ) (f : Bool → Bool → ℝ) :=
  total (fun a b y => joint δ a b y * residual y * f a b)
def collision (p : Table) := total (fun a b y => (p a b y)^2)
def separation (p q : Table) := total (fun a b y => (p a b y - q a b y)^2)

theorem valid {δ : ℝ} (h : |δ| < 1/2) (a b : Bool) :
    0 < prob δ a b ∧ prob δ a b < 1 := by
  obtain ⟨hl,hu⟩ := abs_lt.mp h
  cases a <;> cases b <;> simp [prob, sign] <;> constructor <;> linarith

theorem positive {δ : ℝ} (h : |δ| < 1/2) (a b y : Bool) : 0 < joint δ a b y := by
  have hp := valid h a b
  apply mul_pos (by norm_num : (0:ℝ) < 1/4)
  cases y
  · exact sub_pos.mpr hp.2
  · exact hp.1

theorem pairs_uniform (δ : ℝ) (a b : Bool) : massAB (joint δ) a b = 1/4 := by
  simp [massAB, joint, conditional]
  ring

theorem answers_uniform (δ : ℝ) (y : Bool) : massY (joint δ) y = 1/2 := by
  cases y <;> simp [massY, joint, conditional, prob, sign] <;> ring

theorem normalized (δ : ℝ) : total (joint δ) = 1 := by
  rw [total, answers_uniform, answers_uniform]
  norm_num

theorem residual_law (δ : ℝ) (f : ℝ → ℝ) :
    total (fun a b y => joint δ a b y * f (residual y)) =
      (f (-(1/2)) + f (1/2))/2 := by
  have h (y : Bool) :
      massY (fun a b k => joint δ a b k * f (residual k)) y =
        (1/2) * f (residual y) := by
    rw [← answers_uniform δ y]
    simp only [massY, add_mul]
  rw [total, h, h]
  norm_num [residual, label]
  ring

theorem constant_moment (δ : ℝ) : moment δ (fun _ _ => 1) = 0 := by
  simp [moment, total, massY, residual, label, joint, conditional, prob, sign]
  ring

theorem first_sign (δ : ℝ) : moment δ (fun a _ => sign a) = 0 := by
  simp [moment, total, massY, residual, label, joint, conditional, prob, sign]

theorem second_sign (δ : ℝ) : moment δ (fun _ b => sign b) = 0 := by
  simp [moment, total, massY, residual, label, joint, conditional, prob, sign]

theorem product_sign (δ : ℝ) : moment δ (fun a b => sign a * sign b) = δ := by
  simp [moment, total, massY, residual, label, joint, conditional, prob, sign]
  ring

theorem joint_collision (δ : ℝ) : collision (joint δ) = (1+4*δ^2)/8 := by
  simp [collision, total, massY, joint, conditional, prob, sign]
  ring

theorem independent_uniform (δ : ℝ) (a b y : Bool) :
    independent (joint δ) a b y = 1/8 := by
  rw [independent, pairs_uniform, answers_uniform]
  norm_num

theorem independent_collision (δ : ℝ) : collision (independent (joint δ)) = 1/8 := by
  norm_num [collision, total, massY, independent_uniform]

theorem squared_gap (δ : ℝ) : separation (joint δ) (independent (joint δ)) = δ^2/2 := by
  simp only [separation, independent_uniform]
  simp [total, massY, joint, conditional, prob, sign]
  ring

theorem excess_collision (δ : ℝ) :
    collision (joint δ) - collision (independent (joint δ)) =
      separation (joint δ) (independent (joint δ)) := by
  rw [joint_collision, independent_collision, squared_gap]
  ring

theorem excess_positive {δ : ℝ} (h : δ ≠ 0) :
    collision (independent (joint δ)) < collision (joint δ) := by
  rw [← sub_pos, excess_collision, squared_gap]
  exact div_pos (sq_pos_of_ne_zero h) (by norm_num)

#print axioms valid
#print axioms positive
#print axioms pairs_uniform
#print axioms answers_uniform
#print axioms normalized
#print axioms residual_law
#print axioms constant_moment
#print axioms first_sign
#print axioms second_sign
#print axioms product_sign
#print axioms joint_collision
#print axioms independent_uniform
#print axioms independent_collision
#print axioms squared_gap
#print axioms excess_collision
#print axioms excess_positive

end Collision
