import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

noncomputable section
namespace TokenRank
open Finset Real
variable {V : Type*} [Fintype V] [LinearOrder V]

/-- Include the target itself. A smaller token ID wins a score tie. -/
def leading (z : V → ℝ) (y : V) :=
  univ.filter (fun i => z y < z i ∨ z y = z i ∧ i ≤ y)
def rank (z : V → ℝ) (y : V) : ℕ := (leading z y).card

theorem rank_pos (z : V → ℝ) (y : V) : 0 < rank z y :=
  card_pos.mpr ⟨y, by simp [leading]⟩

theorem leading_mono (z : V → ℝ) (y : V) {f : ℝ → ℝ} (hf : StrictMono f) :
    leading (fun i => f (z i)) y = leading z y := by
  ext i
  simp only [leading, mem_filter, hf.lt_iff_lt, hf.injective.eq_iff]

theorem rank_mono (z : V → ℝ) (y : V) {f : ℝ → ℝ} (hf : StrictMono f) :
    rank (fun i => f (z i)) y = rank z y := by
  unfold rank
  rw [leading_mono z y hf]

theorem rank_calibrated (z : V → ℝ) (y : V) {β : ℝ} (h : 0 < β) (b : ℝ) :
    rank (fun i => β * z i + b) y = rank z y :=
  rank_mono z y (f := fun a => β * a + b)
    (fun _ _ hab => add_lt_add_right (mul_lt_mul_of_pos_left hab h) _)

def mass (z : V → ℝ) (y : V) := ∑ i, exp (z i - z y)
def nll (z : V → ℝ) (y : V) := log (mass z y)

omit [LinearOrder V] in
theorem softmax_loss (z : V → ℝ) (y : V) :
    nll z y = -log (exp (z y) / ∑ i, exp (z i)) := by
  simp only [nll, mass, Real.exp_sub, div_eq_mul_inv, ← Finset.sum_mul]
  rw [← Real.log_inv, mul_inv_rev, inv_inv]

theorem rank_bound (z : V → ℝ) (y : V) :
    (rank z y : ℝ) ≤ mass z y := by
  calc
    _ = ∑ _i ∈ leading z y, (1:ℝ) := by simp [rank]
    _ ≤ ∑ i ∈ leading z y, exp (z i - z y) := by
      apply sum_le_sum
      intro i hi
      apply Real.one_le_exp_iff.mpr
      apply sub_nonneg.mpr
      rcases (mem_filter.mp hi).2 with h | h
      · exact h.le
      · exact h.1.le
    _ ≤ mass z y := sum_le_sum_of_subset_of_nonneg (subset_univ _)
      (fun _ _ _ => (exp_pos _).le)

theorem nll_bound (z : V → ℝ) (y : V) :
    log (rank z y : ℝ) ≤ nll z y :=
  Real.log_le_log (Nat.cast_pos.mpr (rank_pos z y)) (rank_bound z y)

/-- Slack measures log loss above the floor imposed by the order at this target.
It need not be attainable by tuning a single temperature. -/
def slack (z : V → ℝ) (y : V) := log (mass z y / (rank z y : ℝ))

theorem decomposition (z : V → ℝ) (y : V) :
    nll z y = log (rank z y : ℝ) + slack z y := by
  have h : (0:ℝ) < rank z y := Nat.cast_pos.mpr (rank_pos z y)
  unfold slack nll
  rw [Real.log_div (h.trans_le (rank_bound z y)).ne' h.ne']
  ring

theorem slack_nonneg (z : V → ℝ) (y : V) : 0 ≤ slack z y := by
  have h := nll_bound z y
  rw [decomposition] at h
  exact le_of_add_le_add_left (by simpa only [add_zero] using h : log (rank z y : ℝ) + 0 ≤ log (rank z y : ℝ) + slack z y)

theorem fixed_order_gain (z : V → ℝ) (y : V) {f : ℝ → ℝ} (hf : StrictMono f) :
    nll z y - nll (fun i => f (z i)) y = slack z y - slack (fun i => f (z i)) y := by
  rw [decomposition, decomposition, rank_mono z y hf, add_sub_add_left_eq_sub]

theorem topk_certificate (z : V → ℝ) (y : V) (k : ℕ)
    (h : nll z y < log ((k + 1 : ℕ) : ℝ)) : rank z y ≤ k := by
  by_contra h'
  have hr : ((k + 1 : ℕ) : ℝ) ≤ rank z y := Nat.cast_le.mpr (Nat.lt_of_not_ge h')
  exact h.not_ge ((Real.log_le_log (Nat.cast_pos.mpr (Nat.succ_pos k)) hr).trans
    (nll_bound z y))

end TokenRank
#print axioms TokenRank.rank_pos
#print axioms TokenRank.leading_mono
#print axioms TokenRank.rank_mono
#print axioms TokenRank.rank_calibrated
#print axioms TokenRank.softmax_loss
#print axioms TokenRank.rank_bound
#print axioms TokenRank.nll_bound
#print axioms TokenRank.decomposition
#print axioms TokenRank.slack_nonneg
#print axioms TokenRank.fixed_order_gain
#print axioms TokenRank.topk_certificate
