import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Any four losses after intervening on bank share and bank readout.
Coordinates are ordered by restored components. The first letter indicates
the allocation and the second indicates the normalized readout.
-/
namespace BankExchange
noncomputable section
def alloc (rr rd dr dd : ℝ) := ((dd-rd) + (dr-rr))/2
def read (rr rd dr dd : ℝ) := ((dd-dr) + (rd-rr))/2
def interaction (rr rd dr dd : ℝ) := (rd-rr) - (dd-dr)

theorem total (rr rd dr dd : ℝ) :
    alloc rr rd dr dd + read rr rd dr dd = dd-rr := by
  unfold alloc read
  ring

theorem dominance (rr rd dr dd : ℝ) :
    read rr rd dr dd - alloc rr rd dr dd = rd-dr := by
  unfold read alloc
  ring

theorem dominates_iff (rr rd dr dd : ℝ) :
    alloc rr rd dr dd < read rr rd dr dd ↔ dr < rd := by
  rw [← sub_pos, dominance, sub_pos]

theorem order_disagreement (rr rd dr dd : ℝ) :
    interaction rr rd dr dd = (dr-rr) - (dd-rd) := by
  unfold interaction
  ring

theorem allocation_last (rr rd dr dd : ℝ) :
    dr-rr = alloc rr rd dr dd + interaction rr rd dr dd / 2 := by
  unfold alloc interaction
  ring

theorem readout_last (rr rd dr dd : ℝ) :
    rd-rr = read rr rd dr dd + interaction rr rd dr dd / 2 := by
  unfold read interaction
  ring

theorem robust_readout_iff (rr rd dr dd : ℝ) :
    0 < rd-rr ∧ 0 < dd-dr ↔
    |interaction rr rd dr dd|/2 < read rr rd dr dd := by
  rw [div_lt_iff₀ (show (0:ℝ) < 2 by norm_num), abs_lt]
  unfold interaction read
  constructor <;> rintro ⟨h1,h2⟩ <;> constructor <;> linarith

theorem robust_allocation_iff (rr rd dr dd : ℝ) :
    0 < dr-rr ∧ 0 < dd-rd ↔
    |interaction rr rd dr dd|/2 < alloc rr rd dr dd := by
  rw [div_lt_iff₀ (show (0:ℝ) < 2 by norm_num), abs_lt]
  unfold interaction alloc
  constructor <;> rintro ⟨h1,h2⟩ <;> constructor <;> linarith

theorem bounded_total_error (rr dd x y e : ℝ)
    (h1 : |rr - x| ≤ e) (h2 : |dd - y| ≤ e) :
    |(dd-rr) - (y-x)| ≤ 2*e := by
  rw [abs_le] at h1 h2 ⊢
  constructor <;> linarith
end
end BankExchange
#print axioms BankExchange.total
#print axioms BankExchange.dominance
#print axioms BankExchange.dominates_iff
#print axioms BankExchange.order_disagreement
#print axioms BankExchange.allocation_last
#print axioms BankExchange.readout_last
#print axioms BankExchange.robust_readout_iff
#print axioms BankExchange.robust_allocation_iff
#print axioms BankExchange.bounded_total_error
