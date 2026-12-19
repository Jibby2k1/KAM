import Geometry
import Shift

noncomputable section
namespace Gain

def sign (b : Bool) : ℝ := if b then 1 else -1
def bit (j : Bool) (x : Bool × Bool) := sign (if j then x.1 else x.2)
def product (x : Bool × Bool) := bit true x * bit false x
def uniform (_ : Bool × Bool) : ℝ := 1 / 4
def baseline (_ : Bool × Bool) : ℝ := 0
def truth (δ : ℝ) (x : Bool × Bool) := 1 / 2 + δ * product x

theorem truth_valid (δ : ℝ) (hd : |δ| ≤ 1 / 2) (x : Bool × Bool) :
    0 ≤ truth δ x ∧ truth δ x ≤ 1 := by
  obtain ⟨hl, hu⟩ := abs_le.mp hd
  rcases x with ⟨a, b⟩
  cases a <;> cases b <;> norm_num [truth, product, bit, sign] <;> constructor <;> linarith

theorem uniform_nonnegative (x : Bool × Bool) : 0 ≤ uniform x := by norm_num [uniform]

theorem bit_moment (δ : ℝ) (j : Bool) :
    moment uniform (truth δ) baseline (bit j) = 0 := by
  cases j <;> norm_num [moment, Fintype.sum_prod_type, uniform, truth, product, bit, sign,
    prob, baseline]
  ring

theorem product_moment (δ : ℝ) : moment uniform (truth δ) baseline product = δ := by
  norm_num [moment, Fintype.sum_prod_type, uniform, truth, product, bit, sign, prob, baseline]
  ring

theorem product_power : power uniform product = 1 := by
  norm_num [power, Fintype.sum_prod_type, uniform, product, bit, sign]

theorem no_bit_improvement (δ : ℝ) (j : Bool) :
    ¬∃ t, 0 < saving uniform (truth δ) baseline (bit j) t := by
  rw [some_improvement_iff _ _ _ _ uniform_nonnegative, bit_moment]
  simp

theorem gain_or_reversal :
    1 / 8 ≤ saving uniform (truth (1 / 4)) baseline product 1 ∧
    saving uniform (truth (-1 / 4)) baseline product 1 < -1 / 4 := by
  have hp : 0 < power uniform product := by rw [product_power]; exact zero_lt_one
  have h := (saving_bounds uniform (truth (1 / 4)) baseline product 1 uniform_nonnegative).1
  have g := strict_upper uniform (truth (-1 / 4)) baseline product 1
    uniform_nonnegative hp one_ne_zero
  rw [product_power, product_moment] at h
  rw [product_moment, one_mul] at g
  exact ⟨by norm_num at h; exact h, g⟩

theorem safe_example (δ : ℝ) (he : |1 / 4 - δ| ≤ 1 / 8) :
    1 / 32 ≤ saving uniform (truth δ) baseline product (1 / 2) := by
  have h := safe_saving uniform (truth δ) baseline product uniform_nonnegative
    (1 / 4) (1 / 8) 1 zero_lt_one (by rw [product_moment]; exact he) product_power.le
  norm_num [safeStep, shrink, step, guarantee, value] at h
  exact h

theorem unknown_sign :
    safeStep (1 / 4) (1 / 4) 1 = 0 ∧ guarantee (1 / 4) (1 / 4) 1 = 0 :=
  no_edit _ _ _ (by norm_num [abs_le])

#print axioms truth_valid
#print axioms uniform_nonnegative
#print axioms bit_moment
#print axioms product_moment
#print axioms product_power
#print axioms no_bit_improvement
#print axioms gain_or_reversal
#print axioms safe_example
#print axioms unknown_sign

end Gain
