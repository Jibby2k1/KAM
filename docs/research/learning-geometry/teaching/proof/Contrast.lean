import Exchange

noncomputable section
namespace ByKey
open Finset SetMass Gain

variable {I G V : Type} [Fintype I] [Fintype V] [DecidableEq V]

def err (r : I → Row V) (i : I) := hits r i - prob (logits r i)
def ones (I : Type) (_ : I) : ℝ := 1
def saved (r : I → Row V) (h : I → ℝ) (t : ℝ) := categorical r (ones I) h t
def cost (r : I → Row V) (h : I → ℝ) (t : ℝ) := penalty (ones I) (logits r) h t
def nullMean (g : I → G) (r : I → Row V) (h : I → ℝ) (t : ℝ) :=
  avg g fun p => saved r (h ∘ p) t
def nullCost (g : I → G) (r : I → Row V) (h : I → ℝ) (t : ℝ) :=
  avg g fun p => cost r (h ∘ p) t

theorem fixed_average (g : I → G) (f : Equiv.Perm I → ℝ) (c : ℝ)
    (hc : ∀ p ∈ pool g, f p = c) : avg g f = c := by
  rw [avg, sum_congr rfl hc, sum_const, nsmul_eq_mul, mul_div_cancel_left₀ _ (count_pos g).ne']

theorem avg_range (g : I → G) (f : Equiv.Perm I → ℝ) {b : ℝ}
    (hf : ∀ p ∈ pool g, 0 ≤ f p ∧ f p ≤ b) : 0 ≤ avg g f ∧ avg g f ≤ b := by
  have hc := count_pos g
  unfold avg
  constructor
  · exact div_nonneg (sum_nonneg fun p hp => (hf p hp).1) hc.le
  · rw [div_le_iff₀ hc]
    refine (sum_le_sum (g := fun _ => b) fun p hp => (hf p hp).2).trans ?_
    rw [sum_const, nsmul_eq_mul, mul_comm]

theorem exact (r : I → Row V) (h : I → ℝ) (t : ℝ) :
    saved r h t = t * dot (err r) h - cost r h t := by
  simp only [saved, exact_change, moment, err, dot, cost, ones, one_mul]

theorem null_exact (g : I → G) (r : I → Row V) (h : I → ℝ) (t : ℝ) :
    nullMean g r h t = t * between g (err r) h - nullCost g r h t := by
  rw [← shuffle_average]
  simp only [nullMean, nullCost, exact, avg, sum_sub_distrib, ← mul_sum, sub_div, mul_div_assoc]

theorem excess (g : I → G) (r : I → Row V) (h : I → ℝ) (t : ℝ) :
    saved r h t - nullMean g r h t =
      t * residual g (err r) h + nullCost g r h t - cost r h t := by
  rw [exact, null_exact, decomposition g]
  ring

omit [DecidableEq V] in
theorem same_cost (g : I → G) (r : I → Row V) (h : I → ℝ) (t : ℝ)
    (hz : ∀ i j, g i = g j → logits r i = logits r j) :
    nullCost g r h t = cost r h t := by
  apply fixed_average
  intro p hp
  unfold cost penalty
  refine Fintype.sum_equiv p _ _ ?_
  intro i
  simp only [ones, Function.comp_apply, hz (p i) i ((allowed g p).mp hp i)]

theorem matched (g : I → G) (r : I → Row V) (h : I → ℝ) (t : ℝ)
    (hz : ∀ i j, g i = g j → logits r i = logits r j) :
    saved r h t - nullMean g r h t = t * residual g (err r) h := by
  rw [excess, same_cost g r h t hz, add_sub_cancel_right]

omit [DecidableEq V] in
theorem bounds (r : I → Row V) (h : I → ℝ) (t : ℝ) :
    0 ≤ cost r h t ∧ cost r h t ≤ t ^ 2 * (∑ i, h i ^ 2) / 8 := by
  simpa only [cost, power, ones, one_mul] using
    penalty_bound (ones I) (logits r) h t (fun _ => zero_le_one)

omit [DecidableEq V] in
theorem null_bounds (g : I → G) (r : I → Row V) (h : I → ℝ) (t : ℝ) :
    0 ≤ nullCost g r h t ∧ nullCost g r h t ≤ t ^ 2 * (∑ i, h i ^ 2) / 8 := by
  apply avg_range
  intro p _
  have he : (∑ i, (h ∘ p) i ^ 2) = ∑ i, h i ^ 2 := Equiv.sum_comp p (fun i => h i ^ 2)
  rw [← he]
  exact bounds _ _ _

theorem contrast_bound (g : I → G) (r : I → Row V) (h : I → ℝ) (t : ℝ) :
    |saved r h t - nullMean g r h t - t * residual g (err r) h| ≤
      t ^ 2 * (∑ i, h i ^ 2) / 8 := by
  rw [excess, abs_le]
  have hc := bounds r h t
  have hn := null_bounds g r h t
  constructor <;> linarith

theorem beats_shuffle (g : I → G) (r : I → Row V) (h : I → ℝ) (t : ℝ)
    (hc : t ^ 2 * (∑ i, h i ^ 2) / 8 < t * residual g (err r) h) :
    nullMean g r h t < saved r h t := by
  linarith [(abs_le.mp (contrast_bound g r h t)).1]

theorem centered_improves (g : I → G) (r : I → Row V) (h : I → ℝ) :
    (∃ t, 0 < t ∧ 0 < saved r (center g h) t) ↔ 0 < residual g (err r) h := by
  unfold saved
  rw [positive_iff r (ones I) (center g h) (fun _ => zero_le_one), ← centered_moment]
  simp only [moment, dot, err, ones, one_mul]

theorem centered_null (g : I → G) (r : I → Row V) (h : I → ℝ) (t : ℝ) :
    nullMean g r (center g h) t ≤ 0 := by
  rw [null_exact, ← shuffle_average, centered_shuffle, mul_zero, zero_sub]
  exact neg_nonpos.mpr (null_bounds _ _ _ _).1

variable {J : Type} [Fintype J] [Fintype G] [DecidableEq G]

omit [Fintype J] in
theorem disjoint (r : I → Row V) (w : I → ℝ) (g : I → G)
    (g' : J → G) (hg : ∀ i j, g i ≠ g' j) :
    combine (group g') (witness r w (group g)) = fun _ => 0 := by
  funext j
  rw [kernel_prediction]
  apply sum_eq_zero
  intro i _
  have h0 : kernel (group g' j) (group g i) = 0 := by
    unfold kernel
    apply sum_eq_zero
    intro k _
    by_cases hk : g' j = k
    · subst k
      simp [group,hg i j]
    simp [group,hk]
  rw [h0, mul_zero]

theorem disjoint_saving (r : I → Row V) (w : I → ℝ) (g : I → G)
    (r' : J → Row V) (w' : J → ℝ) (g' : J → G) (t : ℝ)
    (hg : ∀ i j, g i ≠ g' j) :
    categorical r' w' (combine (group g') (witness r w (group g))) t = 0 := by
  rw [disjoint _ _ _ _ hg]
  simp [categorical, unchanged]

#print axioms fixed_average
#print axioms avg_range
#print axioms exact
#print axioms null_exact
#print axioms excess
#print axioms same_cost
#print axioms matched
#print axioms bounds
#print axioms null_bounds
#print axioms contrast_bound
#print axioms beats_shuffle
#print axioms centered_improves
#print axioms centered_null
#print axioms disjoint
#print axioms disjoint_saving
end ByKey
