import Restriction
open Coupled Real Finset
noncomputable section
namespace Sharing

variable {V I : Type*} [Fintype V] [DecidableEq V] [Fintype I]
variable {s S : Finset V}

def prob (s : Finset V) (x : V → ℝ) (v : V) :=
  if v ∈ s then exp (x v) / part s x else 0
def fit (s : Finset V) (z : I → V → ℝ) (a : V → ℝ) (i : I) := prob s (z i + a)
def delta (y : I → V) (r : I → V → ℝ) := column r - observed y

omit [Fintype V] in
theorem prob_nonneg (s : Finset V) (x : V → ℝ) (v : V) : 0 ≤ prob s x v := by
  by_cases hv : v ∈ s
  · rw [prob, if_pos hv]
    exact (div_pos (exp_pos _) (part_pos hv x)).le
  · rw [prob, if_neg hv]

theorem prob_sum {v : V} (hv : v ∈ s) (x : V → ℝ) : ∑ w, prob s x w = 1 := by
  have h : ∑ w, prob s x w = ∑ w ∈ s, exp (x w) / part s x := by
    rw [← sum_subset (subset_univ s) (f := prob s x)
      (fun w _ hw => by rw [prob, if_neg hw])]
    exact sum_congr rfl (fun w hw => if_pos hw)
  rw [h]
  simp only [div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ (part_pos hv x).ne'

theorem supported_row {r : V → ℝ} (h : ∑ v, r v = 1)
    (hz : ∀ v, v ∉ S → r v = 0) (x : V → ℝ) :
    log (part S x) = entropy r + weighted r x + kl r (prob S x) := by
  have he (v : V) : r v * log (r v / prob S x v) =
      r v * log (r v) - r v * (x v - log (part S x)) := by
    by_cases hv : v ∈ S
    · have hp := part_pos hv x
      rw [prob, if_pos hv, weighted_log_ratio _ (div_pos (exp_pos _) hp),
        log_div (exp_pos _).ne' hp.ne', log_exp]
    · simp [hz v hv]
  simp only [kl, he, mul_sub, sum_sub_distrib, ← Finset.sum_mul, h, one_mul,
    entropy, sum_neg_distrib, weighted]
  ring

theorem prob_kl {v : V} (hv : v ∈ s) (hs : s ⊆ S) (x w : V → ℝ) :
    0 ≤ kl (prob s x) (prob S w) := by
  rw [kl_slack (prob_sum hv x) (prob_sum (hs hv) w)]
  apply sum_nonneg
  intro t _
  by_cases ht : t ∈ S
  · apply slack_nonneg (prob_nonneg s x t)
    rw [prob, if_pos ht]
    exact div_pos (exp_pos _) (part_pos ht w)
  · have hn : t ∉ s := fun h => ht (hs h)
    simp [slack, prob, ht, hn]

theorem residual {r : I → V → ℝ} (hr : ∀ i, ∑ v, r i v = 1)
    (hz : ∀ i v, v ∉ S → r i v = 0) (z : I → V → ℝ) (y : I → V) (b : V → ℝ) :
    restricted S z y b - lower z r y =
      (∑ i, kl (r i) (fit S z b i)) + weighted (delta y r) b := by
  have he (i : I) := supported_row (hr i) (hz i) (z i + b)
  have hd : weighted (delta y r) b = (∑ i, weighted (r i) b) - ∑ i, b (y i) := by
    rw [← column_pair, ← observed_pair]
    simp only [weighted, delta, Pi.sub_apply, sub_mul, sum_sub_distrib]
  rw [hd]
  simp only [restricted, he, weighted_add, Pi.add_apply, sum_sub_distrib,
    sum_add_distrib, fit, lower]
  ring

theorem for_local_fit {y : I → V} (hy : ∀ i, y i ∈ s)
    (z : I → V → ℝ) (a : V → ℝ) :
    restricted s z y a - lower z (fit s z a) y = weighted (delta y (fit s z a)) a := by
  have hz (i : I) (v : V) (hv : v ∉ s) : fit s z a i v = 0 := if_neg hv
  rw [residual (r := fit s z a) (fun i => prob_sum (hy i) (z i + a)) hz]
  have hd (i : I) : kl (fit s z a i) (fit s z a i) = 0 := by
    apply sum_eq_zero
    intro v _
    by_cases hv : fit s z a i v = 0
    · simp [hv]
    · rw [div_self hv, log_one, mul_zero]
  simp [hd]

theorem compare_fit {y : I → V} (hy : ∀ i, y i ∈ s) (hs : s ⊆ S)
    (z : I → V → ℝ) (a b : V → ℝ) :
    restricted S z y b - restricted s z y a =
      (∑ i, kl (fit s z a i) (fit S z b i)) + weighted (delta y (fit s z a)) (b - a) := by
  have hz (i : I) (v : V) (hv : v ∉ S) : fit s z a i v = 0 := if_neg (mt (@hs v) hv)
  have hd := residual (r := fit s z a) (fun i => prob_sum (hy i) _) hz z y b
  have he : weighted (delta y (fit s z a)) (b - a) =
      weighted (delta y (fit s z a)) b - weighted (delta y (fit s z a)) a := by
    simp only [weighted, Pi.sub_apply, mul_sub, sum_sub_distrib]
  rw [he]
  linarith [for_local_fit hy z a]

theorem local_infimum [Nonempty V] {y : I → V} (hy : ∀ i, y i ∈ s)
    (z : I → V → ℝ) (a : V → ℝ) (hc : column (fit s z a) = observed y) :
    restricted s z y a = ⨅ c, nll z y c := by
  have h := enclosure (r := fit s z a) (fun _ _ => prob_nonneg _ _ _)
    (fun i => prob_sum (hy i) _) hc hy z a
  have he := for_local_fit hy z a
  simp only [delta, hc, sub_self, weighted, Pi.zero_apply, zero_mul, sum_const_zero,
    sub_eq_zero] at he
  exact le_antisymm (he.le.trans h.1) h.2

-- Groups may differ in size.
section Groups
variable {G : Type*} [Fintype G] {R : G → Type*} [∀ g, Fintype (R g)]
variable (z : ∀ g, R g → V → ℝ) (y : ∀ g, R g → V)
variable {A : G → Finset V} (a : G → V → ℝ) (b : V → ℝ)

theorem sharing_residual (hy : ∀ g i, y g i ∈ A g) (hs : ∀ g, A g ⊆ S) :
    (∑ g, restricted S (z g) (y g) b) - (∑ g, restricted (A g) (z g) (y g) (a g)) =
    (∑ g, ∑ i, kl (fit (A g) (z g) (a g) i) (fit S (z g) b i)) +
    ∑ g, weighted (delta (y g) (fit (A g) (z g) (a g))) (b - a g) := by
  rw [← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl (fun g _ => compare_fit (hy g) (hs g) _ _ _)

theorem sharing_exact (hy : ∀ g i, y g i ∈ A g) (hs : ∀ g, A g ⊆ S)
    (hc : ∀ g, column (fit (A g) (z g) (a g)) = observed (y g)) :
    (∑ g, restricted S (z g) (y g) b) - (∑ g, restricted (A g) (z g) (y g) (a g)) =
      (∑ g, ∑ i, kl (fit (A g) (z g) (a g) i) (fit S (z g) b i)) := by
  rw [sharing_residual z y a b hy hs]
  simp [delta, hc, weighted]

theorem sharing_dual (r : ∀ g, R g → V → ℝ) (L : G → ℝ)
    (hr : ∀ g i, ∑ v, r g i v = 1) (hz : ∀ g i v, v ∉ S → r g i v = 0)
    (hc : ∀ g, column (r g) = observed (y g))
    (he : ∀ g, L g = lower (z g) (r g) (y g)) :
    (∑ g, restricted S (z g) (y g) b) - (∑ g, L g) =
      (∑ g, ∑ i, kl (r g i) (fit S (z g) b i)) := by
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro g _
  rw [he, residual (hr g) (hz g)]
  simp [weighted, delta, hc]

theorem shared_optimal (hy : ∀ g i, y g i ∈ S)
    (hc : ∀ v, ∑ g, delta (y g) (fit S (z g) b) v = 0) (c : V → ℝ) :
    (∑ g, restricted S (z g) (y g) b) ≤ ∑ g, restricted S (z g) (y g) c := by
  have he : ∑ g, weighted (delta (y g) (fit S (z g) b)) (c - b) = 0 := by
    unfold weighted
    rw [sum_comm]
    simp only [← sum_mul, hc, zero_mul, sum_const_zero]
  rw [← sub_nonneg, sharing_residual z y (fun _ => b) c hy (fun _ => Subset.rfl), he, add_zero]
  exact sum_nonneg (fun g _ => sum_nonneg (fun i _ => prob_kl (hy g i) Subset.rfl _ _))

end Groups
end Sharing
#print axioms Sharing.prob_nonneg
#print axioms Sharing.prob_sum
#print axioms Sharing.supported_row
#print axioms Sharing.prob_kl
#print axioms Sharing.residual
#print axioms Sharing.for_local_fit
#print axioms Sharing.compare_fit
#print axioms Sharing.local_infimum
#print axioms Sharing.sharing_residual
#print axioms Sharing.sharing_exact
#print axioms Sharing.sharing_dual
#print axioms Sharing.shared_optimal
