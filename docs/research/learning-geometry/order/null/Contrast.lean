import Shuffle

open Finset
noncomputable section
namespace ResidualNull
variable {I D : Type*} [Fintype I] [Fintype D] {x : I → D → ℝ}

theorem mean_dot_zero (hx : centered x) (z : D → ℝ) :
    avg (fun i => dot (x i) z) = 0 := by
  unfold centered at hx
  unfold avg dot
  rw [sum_comm]
  simp only [← Finset.sum_mul, hx, zero_mul, sum_const_zero, zero_div]

theorem avg_dot_zero (hx : centered x) (z : D → ℝ) :
    avg (fun i => dot z (x i)) = 0 := by
  unfold centered at hx
  unfold avg dot
  rw [sum_comm]
  simp only [← Finset.mul_sum, hx, mul_zero, sum_const_zero, zero_div]

theorem split_dot (x y u v : D → ℝ) :
    dot (x + u) (y + v) = dot x y + dot x v + dot u y + dot u v := by
  simp only [dot, Pi.add_apply, add_mul, mul_add, sum_add_distrib]
  ring

def correction (x : I → D → ℝ) := energy x / ((Fintype.card I : ℝ) - 1)
def shifted (x d : I → D → ℝ) (π : Shuffle I) := fun i => x (π i) + d i

variable [Fintype (Shuffle I)]

theorem centered_score (hn : 1 < Fintype.card I) (hx : centered x) (w : I → I → ℝ) :
    avg (fun π : Shuffle I => score w (fun i j => gram x (π i) (π j))) =
      -(off w * correction x) := by
  rw [shuffled_score hn w (gram x), distinct_centered hx, correction, neg_div, mul_neg]

theorem shift_pair (hn : 1 < Fintype.card I) (hx : centered x) (d : I → D → ℝ)
    {i j : I} (h : i ≠ j) :
    avg (fun π : Shuffle I => gram (shifted x d π) i j) = gram d i j - correction x := by
  have h1 : avg (fun π : Shuffle I => dot (x (π i)) (d j)) = 0 :=
    (slot_mean (fun k => dot (x k) (d j)) i).trans (mean_dot_zero hx _)
  have h2 : avg (fun π : Shuffle I => dot (d i) (x (π j))) = 0 :=
    (slot_mean (fun k => dot (d i) (x k)) j).trans (avg_dot_zero hx _)
  have h3 : avg (fun π : Shuffle I => dot (x (π i)) (x (π j))) =
      -(energy x) / ((Fintype.card I : ℝ) - 1) :=
    (shuffled_pair hn (gram x) h).trans (distinct_centered hx)
  simp only [gram, shifted, split_dot, avg_add, h1, h2, h3, avg_const, correction]
  ring

theorem shift_score (hn : 1 < Fintype.card I) (hx : centered x) (w : I → I → ℝ)
    (d : I → D → ℝ) :
    avg (fun π => score w (gram (shifted x d π))) =
      score w (gram d) - off w * correction x := by
  rw [score_avg w (fun π => gram (shifted x d π))]
  unfold score
  rw [off_congr (g := fun i j => w i j * (gram d i j - correction x))
    (fun i j h => congrArg (fun t => w i j * t) (shift_pair hn hx d h))]
  simp only [off, mul_sub, sum_sub_distrib, ← Finset.sum_mul, sub_mul]
  ring

theorem zero_mean (hn : 1 < Fintype.card I) (hx : centered x) (w : I → I → ℝ)
    (d : I → D → ℝ) :
    avg (fun π => score w (gram (shifted x d π)) -
      (score w (gram d) - off w * correction x)) = 0 := by
  rw [avg_sub, avg_const, shift_score hn hx]
  exact sub_self _

theorem labels_only [Nonempty I] (hn : 1 < Fintype.card I)
    (y p : I → D → ℝ) (w : I → I → ℝ) :
    avg (fun π : Shuffle I => score w (gram (fun i => y (π i) - p i))) =
      score w (gram (fun i => meanVec y - p i)) - off w * correction (demean y) := by
  have he (π : Shuffle I) :
      (fun i => y (π i) - p i) =
        shifted (demean y) (fun i => meanVec y - p i) π := by
    funext i d
    simp only [Pi.sub_apply, shifted, Pi.add_apply, demean]
    ring
  simp only [he]
  exact shift_score hn (empirical_center y) _ _

theorem uncentered_score [Nonempty I] (hn : 1 < Fintype.card I)
    (x : I → D → ℝ) (w : I → I → ℝ) :
    avg (fun π : Shuffle I => score w (fun i j => gram x (π i) (π j))) =
      off w * (dot (meanVec x) (meanVec x) - correction (demean x)) := by
  have h := labels_only hn x (fun _ => 0) w
  simp only [sub_zero] at h
  rw [mul_sub]
  have he : score w (gram (fun _ => meanVec x)) = off w * dot (meanVec x) (meanVec x) := by
    simp only [score, off, gram, ← Finset.sum_mul, sub_mul]
  rw [he] at h
  exact h

omit [Fintype (Shuffle I)] in
theorem strictly_negative (hn : 1 < Fintype.card I) (hx : centered x)
    {i : I} {d : D} (h : x i d ≠ 0) : pairMean (gram x) < 0 := by
  have hn' : 1 < (Fintype.card I : ℝ) := Nat.one_lt_cast.mpr hn
  have hq (j : I) : 0 ≤ gram x j j := sum_nonneg (fun k _ => mul_self_nonneg _)
  have hv : 0 < gram x i i :=
    (mul_self_pos.mpr h).trans_le (single_le_sum
      (f := fun k => x i k * x i k) (fun _ _ => mul_self_nonneg _) (mem_univ d))
  have he : 0 < energy x := div_pos
    (hv.trans_le (single_le_sum (fun j _ => hq j) (mem_univ i))) (lt_trans zero_lt_one hn')
  rw [distinct_centered hx]
  exact div_neg_of_neg_of_pos (neg_neg_of_pos he) (sub_pos.mpr hn')

def finiteShuffles (A : Type*) [Fintype A] : Fintype (Shuffle A) := Fintype.ofFinite _

end ResidualNull
#print axioms ResidualNull.mean_dot_zero
#print axioms ResidualNull.avg_dot_zero
#print axioms ResidualNull.split_dot
#print axioms ResidualNull.centered_score
#print axioms ResidualNull.shift_pair
#print axioms ResidualNull.shift_score
#print axioms ResidualNull.zero_mean
#print axioms ResidualNull.labels_only
#print axioms ResidualNull.uncentered_score
#print axioms ResidualNull.strictly_negative
