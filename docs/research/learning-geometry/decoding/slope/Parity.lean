import Curvature

noncomputable section
namespace Broad

def quarter (_ : Bool × Bool) : ℝ := 1 / 4
def parity (x : Bool × Bool) : ℝ := if x.1 = x.2 then 1 else -1
def bits (x : Bool × Bool) (f : Bool) : ℝ :=
  if (if f then x.1 else x.2) then 1 else 0

theorem balanced : ∑ x, quarter x * parity x = 0 := by
  norm_num [Fintype.sum_prod_type, quarter, parity]

theorem unit_mass : mass quarter = 1 := by
  norm_num [mass, Fintype.sum_prod_type, quarter]

theorem hidden (f : Bool) : moment (quarter * parity) bits f = 0 := by
  cases f <;> norm_num [moment, Fintype.sum_prod_type, quarter, parity, bits]

theorem interaction (f g : Bool) :
    mixed (quarter * parity) bits f g = if f = g then 0 else 1 / 4 := by
  cases f <;> cases g <;> norm_num [mixed, Fintype.sum_prod_type, quarter, parity, bits]

theorem parity_derivatives :
    deriv (logScore quarter parity bits) 0 = 0 ∧
    deriv (deriv (logScore quarter parity bits)) 0 = 1 / 2 := by
  have hw : mass quarter ≠ 0 := by rw [unit_mass]; exact one_ne_zero
  refine ⟨(slope_zero_iff _ _ _ balanced hw).mpr hidden, ?_⟩
  rw [(log_curvature _ _ _ balanced hw hidden).deriv]
  norm_num [unit_mass, curvature, interaction]

theorem parity_sums (s : ℝ) :
    kernelSum (quarter * parity) bits s = (1 - Real.exp (-s)) ^ 2 / 4 ∧
    kernelSum quarter bits s = (1 + Real.exp (-s)) ^ 2 / 4 := by
  have he : Real.exp (-(s * 2)) = Real.exp (-s) * Real.exp (-s) := by
    rw [← Real.exp_add]
    congr 1
    ring
  norm_num [kernelSum, pair, distance, bits, quarter, parity, Fintype.sum_prod_type, he]
  constructor <;> ring

theorem parity_positive {s : ℝ} (hs : 0 < s) : 0 < logScore quarter parity bits s := by
  obtain ⟨hn, hd⟩ := parity_sums s
  rw [logScore, ratio, hn, hd]
  have hp := Real.exp_lt_one_iff.mpr (neg_neg_of_pos hs)
  have hnz : 0 < 1 - Real.exp (-s) := sub_pos.mpr hp
  have hdz : 0 < 1 + Real.exp (-s) := add_pos zero_lt_one (Real.exp_pos _)
  apply Real.log_pos
  exact lt_add_of_pos_right _ (div_pos (div_pos (pow_pos hnz _) (by norm_num))
    (div_pos (pow_pos hdz _) (by norm_num)))

#print axioms balanced
#print axioms unit_mass
#print axioms hidden
#print axioms interaction
#print axioms parity_derivatives
#print axioms parity_sums
#print axioms parity_positive

end Broad
