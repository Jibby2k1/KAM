import Weights
open Real
noncomputable section
namespace SoftMatch
variable {p q t : ℝ} {d : Table}

def sim (t : ℝ) (d : Table) (i j : Slot) := exp (-(t * (d i j)^2))
def contrast (E : Table) := (E 0 2 + E 1 3) - (E 0 3 + E 1 2)

theorem sim_symmetric (hs : ∀ i j, d i j = d j i) (t : ℝ) (i j : Slot) :
    sim t d i j = sim t d j i := by
  rw [sim, sim, hs i j]

theorem sim_diagonal (hd : ∀ i, d i i = 0) (t : ℝ) (i : Slot) : sim t d i i = 1 := by
  simp [sim, hd]

theorem sim_range (ht : 0 ≤ t) (d : Table) (i j : Slot) :
    0 < sim t d i j ∧ sim t d i j ≤ 1 := by
  refine ⟨exp_pos _, exp_le_one_iff.mpr ?_⟩
  exact neg_nonpos.mpr (mul_nonneg ht (sq_nonneg _))

theorem exponential (h0 : 0 ≤ p) (h1 : p ≤ 1)
    (hs : ∀ i j, d i j = d j i) (hd : ∀ i, d i i = 0) (t : ℝ) :
    ratio p (sim t d) = 4 / 5 + (1 / 10) *
      (p * (sim t d 0 2 + sim t d 1 3) + (1-p) * (sim t d 0 3 + sim t d 1 2)) :=
  two_matchings h0 h1 _ (sim_symmetric hs t) (sim_diagonal hd t)

theorem score_range (h0 : 0 ≤ p) (h1 : p ≤ 1)
    (hs : ∀ i j, d i j = d j i) (hd : ∀ i, d i i = 0) (ht : 0 ≤ t) :
    4 / 5 < ratio p (sim t d) ∧ ratio p (sim t d) ≤ 1 := by
  rw [exponential h0 h1 hs hd]
  have u := add_pos (sim_range ht d 0 2).1 (sim_range ht d 1 3).1
  have v := add_pos (sim_range ht d 0 3).1 (sim_range ht d 1 2).1
  have u' := add_le_add (sim_range ht d 0 2).2 (sim_range ht d 1 3).2
  have v' := add_le_add (sim_range ht d 0 3).2 (sim_range ht d 1 2).2
  have h2 := sub_nonneg.mpr h1
  constructor
  · rcases h0.eq_or_lt with h | h
    · subst p
      linarith
    · linarith [mul_pos h u, mul_nonneg h2 v.le]
  · linarith [mul_le_mul_of_nonneg_left u' h0, mul_le_mul_of_nonneg_left v' h2]

theorem score_change (hp : 0 ≤ p) (hp' : p ≤ 1) (hq : 0 ≤ q) (hq' : q ≤ 1)
    {E : Table} (hs : ∀ i j, E i j = E j i) (hd : ∀ i, E i i = 1) :
    ratio p E - ratio q E = (p-q) * contrast E / 10 := by
  rw [two_matchings hp hp' E hs hd, two_matchings hq hq' E hs hd, contrast]
  ring

theorem sensitivity (hp : 0 ≤ p) (hp' : p ≤ 1) (hq : 0 ≤ q) (hq' : q ≤ 1)
    (hs : ∀ i j, d i j = d j i) (hd : ∀ i, d i i = 0) (ht : 0 ≤ t) :
    |ratio p (sim t d) - ratio q (sim t d)| ≤ |p-q| / 5 := by
  have hc : |contrast (sim t d)| ≤ 2 := by
    rw [contrast, abs_le]
    constructor <;> linarith [(sim_range ht d 0 2).1, (sim_range ht d 0 2).2,
      (sim_range ht d 1 3).1, (sim_range ht d 1 3).2,
      (sim_range ht d 0 3).1, (sim_range ht d 0 3).2,
      (sim_range ht d 1 2).1, (sim_range ht d 1 2).2]
  rw [score_change hp hp' hq hq' (sim_symmetric hs t) (sim_diagonal hd t),
    abs_div, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 10)]
  linarith [mul_le_mul_of_nonneg_left hc (abs_nonneg (p-q))]

theorem zero_scale (h0 : 0 ≤ p) (h1 : p ≤ 1) (d : Table) : ratio p (sim 0 d) = 1 := by
  rw [normalized_score]
  simpa only [sim, zero_mul, neg_zero, exp_zero, mul_one] using joint_total h0 h1

end SoftMatch
#print axioms SoftMatch.sim_symmetric
#print axioms SoftMatch.sim_diagonal
#print axioms SoftMatch.sim_range
#print axioms SoftMatch.exponential
#print axioms SoftMatch.score_range
#print axioms SoftMatch.score_change
#print axioms SoftMatch.sensitivity
#print axioms SoftMatch.zero_scale
