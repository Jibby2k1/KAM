import Movement

open Equiv
noncomputable section
namespace Routing

variable {I : Type*} [Fintype I] [Nonempty I]
attribute [local instance] permutations

def mean (a : I → Weight) : Weight :=
  ⟨avg (fun i => (a i).val), avg_nonneg (fun i => (a i).property.1),
    (avg_le (fun i => (a i).property.2)).trans_eq (avg_const _)⟩

theorem preserve (a : I → Weight) (u : Weight) :
    mean (fun i => step (mean a) (a i) u) = mean a := by
  apply Subtype.ext
  change avg (fun i => (mean a).val + u.val * ((a i).val - (mean a).val)) = (mean a).val
  rw [avg_add, avg_const]
  have he : (fun i => u.val * ((a i).val - (mean a).val)) =
      (fun i => ((a i).val - (mean a).val) * u.val) := funext fun _ => mul_comm _ _
  rw [he, avg_mul, avg_sub, avg_const]
  change (mean a).val + ((mean a).val - (mean a).val) * u.val = _
  ring

theorem centered (a : I → Weight) (r : Row) :
    avg (fun j => motion r (mean a) (a j)) = 0 := by
  unfold motion
  rw [avg_mul, avg_sub, avg_const]
  exact show ((mean a).val - (mean a).val) * slope r (mean a) = 0 from by ring

/-- The linear benefit is a pairwise covariance with the slope of the realized log score. -/
theorem pair_reward (r : I → Row) (a : I → Weight) :
    benefit r (mean a) a = avg (fun i => avg (fun j =>
      ((a i).val-(a j).val) * (slope (r i) (mean a)-slope (r j) (mean a)))) / 2 := by
  let f (i j : I) := motion (r i) (mean a) (a j)
  have h := reassignment f
  rw [permutation_mean] at h
  have hz : avg (fun i => avg (f i)) = 0 := by
    calc
      _ = avg (fun _ : I => (0:ℝ)) := by
        apply congrArg avg
        funext i
        exact centered a (r i)
      _ = 0 := avg_const _
  rw [hz, sub_zero] at h
  refine h.trans ?_
  congr 1
  apply congrArg avg
  funext i
  apply congrArg avg
  funext j
  unfold f motion
  ring

theorem pair_skill (r : I → Row) (a : I → Weight) :
    benefit r (mean a) a = avg (fun i => avg (fun j =>
      gap (r i) (r j) (a i) (a j) * ((r i).p * (r j).p) /
        (mix (r i) (mean a) * mix (r j) (mean a)))) / 2 := by
  rw [pair_reward]
  congr 1
  apply congrArg avg
  funext i
  apply congrArg avg
  funext j
  rw [slope_diff]
  unfold gap
  ring

theorem monotone_viable (r : I → Row) (a : I → Weight)
    (h : ∀ i j, 0 ≤ gap (r i) (r j) (a i) (a j))
    (i j : I) (hij : 0 < gap (r i) (r j) (a i) (a j)) :
    ∃ u : Weight, 0 < u.val ∧
      fixed r (mean a) < assigned r (fun k => step (mean a) (a k) u) := by
  rw [viable, pair_skill]
  have hx (k l : I) := div_nonneg
    (mul_nonneg (h k l) (mul_pos (r k).hp (r l).hp).le)
    (mul_pos (mix_pos (r k) (mean a)) (mix_pos (r l) (mean a))).le
  refine div_pos (avg_pos (fun k => avg_nonneg (hx k)) i (avg_pos (hx i) j ?_)) (by norm_num)
  exact div_pos (mul_pos hij (mul_pos (r i).hp (r j).hp))
    (mul_pos (mix_pos _ _) (mix_pos _ _))

/-- Expected penalty from allocating the same multiset of steps without conditioning. -/
def dispersion (r : I → Row) (a : I → Weight) :=
  avg (fun i => avg (fun j => penalty (motion (r i) (mean a) (a j))))

theorem loss_of_scatter (r : I → Row) (a : I → Weight) :
    fixed r (mean a) - shuffled r a = dispersion r a := by
  rw [fixed, shuffled, permutation_mean (fun i j => score (r i) (a j)), ← avg_sub]
  unfold dispersion
  apply congrArg avg
  funext i
  rw [← neg_sub]
  have h : avg (fun j => score (r i) (a j)) - score (r i) (mean a) =
      avg (fun j => score (r i) (a j) - score (r i) (mean a)) := by
    rw [avg_sub, avg_const]
  rw [h]
  simp_rw [exact_row]
  rw [avg_sub, centered, zero_sub, neg_neg]

theorem scatter_nonnegative (r : I → Row) (a : I → Weight) :
    0 ≤ dispersion r a :=
  avg_nonneg (fun i => avg_nonneg
    (fun j => (penalty_bounds _ (possible (r i) (mean a) (a j))).1))

theorem scatter_strict (r : I → Row) (a : I → Weight)
    (i j : I) (hi : (r i).q ≠ (r i).p) (hj : (a j).val ≠ (mean a).val) :
    shuffled r a < fixed r (mean a) := by
  rw [← sub_pos, loss_of_scatter]
  have hn (k l : I) := (penalty_bounds _ (possible (r k) (mean a) (a l))).1
  apply avg_pos (fun k => avg_nonneg (hn k)) i
  apply avg_pos (hn i) j
  exact penalty_strict _ (possible _ _ _)
    (mul_ne_zero (sub_ne_zero.mpr hj)
      (div_ne_zero (sub_ne_zero.mpr hi) (mix_pos _ _).ne'))

theorem break_even (r : I → Row) (a : I → Weight) :
    fixed r (mean a) < assigned r a ↔ dispersion r a < assigned r a - shuffled r a := by
  rw [← loss_of_scatter, sub_lt_sub_iff_right]

theorem shuffle_surplus (r : I → Row) (a : I → Weight) :
    assigned r a - shuffled r a =
    benefit r (mean a) a - cost r (mean a) a + dispersion r a := by
  rw [← exact_gain, ← loss_of_scatter]
  ring

end Routing

#print axioms Routing.preserve
#print axioms Routing.centered
#print axioms Routing.pair_reward
#print axioms Routing.pair_skill
#print axioms Routing.monotone_viable
#print axioms Routing.loss_of_scatter
#print axioms Routing.scatter_nonnegative
#print axioms Routing.scatter_strict
#print axioms Routing.break_even
#print axioms Routing.shuffle_surplus
