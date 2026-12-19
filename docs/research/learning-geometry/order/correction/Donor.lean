import ScoreCorrection
import Shuffle

open Finset Coupled ResidualNull
noncomputable section
namespace ScoreCorrection
variable {I V : Type*} [Fintype I] [Fintype V]
variable {w : I → ℝ} {r : I → V → ℝ} {p : V → ℝ}

def weight (w : I → ℝ) (i : I) := w i - 1 / (Fintype.card I : ℝ)
def move (w : I → ℝ) (r : I → V → ℝ) (π : Shuffle I) (v : V) :=
  ∑ i, weight w i * r (π i) v

theorem weight_sum [Nonempty I] (hw : ∑ i, w i = 1) :
    ∑ i, weight w i = 0 := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := (Nat.cast_pos.mpr Fintype.card_pos).ne'
  simp only [weight, sum_sub_distrib, hw, sum_const, card_univ, nsmul_eq_mul]
  field_simp
  ring

theorem move_sum (hr : ∀ i, ∑ v, r i v = 0) (w : I → ℝ) (π : Shuffle I) :
    ∑ v, move w r π v = 0 := by
  unfold move
  rw [sum_comm]
  simp only [← mul_sum, hr, mul_zero, sum_const_zero]

variable [Nonempty I] [Fintype (Shuffle I)]

omit [Fintype V] in
theorem mean_move (hw : ∑ i, w i = 1) (r : I → V → ℝ) (v : V) :
    avg (fun π => move w r π v) = 0 := by
  have hm (i : I) : avg (fun π : Shuffle I => r (π i) v) = avg (fun j => r j v) :=
    slot_mean (fun j => r j v) i
  simp only [move, avg_sum, avg_mul, hm, ← sum_mul, weight_sum hw, zero_mul]

variable [DecidableEq V]

theorem mean_alignment (hw : ∑ i, w i = 1) (r : I → V → ℝ) (p : V → ℝ) (y : V) :
    avg (fun π => alignment p y (move w r π)) = 0 := by
  simp only [alignment, weighted, avg_sum, avg_mul, mean_move hw, mul_zero, sum_const_zero]

variable [Nonempty V]

theorem mean_saving (hw : ∑ i, w i = 1) (r : I → V → ℝ) (hs : ∑ v, p v = 1) (y : V) :
    avg (fun π => saving p y (move w r π)) = -avg (fun π => price p (move w r π)) := by
  simp only [finite_saving hs, avg_sub, mean_alignment hw, zero_sub]

theorem mean_nonpos (hw : ∑ i, w i = 1) (r : I → V → ℝ)
    (hp : ∀ v, 0 < p v) (hs : ∑ v, p v = 1) (y : V) :
    avg (fun π => saving p y (move w r π)) ≤ 0 := by
  rw [mean_saving hw r hs y, neg_nonpos]
  exact div_nonneg (sum_nonneg (fun _ _ => price_nonneg hp hs _)) (Nat.cast_nonneg _)

theorem mean_zero_iff (hw : ∑ i, w i = 1) (hr : ∀ i, ∑ v, r i v = 0)
    (hp : ∀ v, 0 < p v) (hs : ∑ v, p v = 1) (y : V) :
    avg (fun π => saving p y (move w r π)) = 0 ↔ ∀ π, move w r π = 0 := by
  have hn : (Fintype.card (Shuffle I) : ℝ) ≠ 0 :=
    (Nat.cast_pos.mpr Fintype.card_pos).ne'
  rw [mean_saving hw r hs y, neg_eq_zero, avg, div_eq_zero_iff, or_iff_left hn,
    sum_eq_zero_iff_of_nonneg (fun π _ => price_nonneg hp hs (move w r π))]
  constructor
  · intro h π
    obtain ⟨c, hc⟩ := (price_zero hp hs _).mp (h π (mem_univ π))
    have hm := move_sum hr w π
    rw [funext hc, sum_const, card_univ, nsmul_eq_mul] at hm
    have hv : (Fintype.card V : ℝ) ≠ 0 := (Nat.cast_pos.mpr Fintype.card_pos).ne'
    have hz := (mul_eq_zero.mp hm).resolve_left hv
    funext v
    exact (hc v).trans hz
  · intro h π _
    exact (price_zero hp hs _).mpr ⟨0, fun v => congrFun (h π) v⟩

theorem strict_cost (hw : ∑ i, w i = 1) (hr : ∀ i, ∑ v, r i v = 0)
    (hp : ∀ v, 0 < p v) (hs : ∑ v, p v = 1) (y : V)
    {i j a b : I} {v : V} (hw' : w i ≠ w j) (hr' : r a v ≠ r b v) :
    avg (fun π => saving p y (move w r π)) < 0 := by
  classical
  refine lt_of_le_of_ne (mean_nonpos hw r hp hs y) ?_
  intro he
  have hm := (mean_zero_iff hw hr hp hs y).mp he
  have hij : i ≠ j := fun h => hw' (congrArg w h)
  have hab : a ≠ b := fun h => hr' (congrArg (fun t => r t v) h)
  obtain ⟨π, h1, h2⟩ := two_slots hij hab
  let τ := (Equiv.swap i j).trans π
  have diff (k : I) :
      weight w k * r (π k) v - weight w k * r (τ k) v =
      (if k = i then weight w i * (r a v - r b v) else 0) +
      (if k = j then weight w j * (r b v - r a v) else 0) := by
    by_cases hi : k = i
    · subst k
      simp [τ, h1, h2, hij, mul_sub]
    by_cases hj : k = j
    · subst k
      simp [τ, h1, h2, hi, mul_sub]
    simp only [τ, Equiv.trans_apply, Equiv.swap_apply_of_ne_of_ne hi hj,
      if_neg hi, if_neg hj, sub_self, zero_add]
  have h : move w r π v - move w r τ v = 0 := by rw [hm, hm, sub_self]
  unfold move at h
  rw [← sum_sub_distrib] at h
  simp only [diff, sum_add_distrib, sum_ite_eq', mem_univ, if_true] at h
  unfold weight at h
  apply mul_ne_zero (sub_ne_zero.mpr hw') (sub_ne_zero.mpr hr')
  linarith

end ScoreCorrection
#print axioms ScoreCorrection.weight_sum
#print axioms ScoreCorrection.move_sum
#print axioms ScoreCorrection.mean_move
#print axioms ScoreCorrection.mean_alignment
#print axioms ScoreCorrection.mean_saving
#print axioms ScoreCorrection.mean_nonpos
#print axioms ScoreCorrection.mean_zero_iff
#print axioms ScoreCorrection.strict_cost
