import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
### Direct supervision on eligible route blocks

The exact auxiliary objective gives credit to the combined probability of gold blocks.
Gold and other exponential masses are held fixed except for a common additive shift to
all gold logits. The derivative is with respect to this isolated shift.
-/

namespace KAM.RouteSupervision

noncomputable def expMass {I : Type*} (s : Finset I) (score : I → ℝ) : ℝ :=
  ∑ i ∈ s, Real.exp (score i)

noncomputable def groupLoss (gold other : ℝ) : ℝ :=
  Real.log (gold + other) - Real.log gold

theorem expMass_positive {I : Type*} (s : Finset I) (nonempty : s.Nonempty) (score : I → ℝ) :
    0 < expMass s score := by
  exact Finset.sum_pos (fun i _ => Real.exp_pos (score i)) nonempty

/-- The log-sum-exp difference used in training is negative log combined gold probability. -/
theorem groupLoss_eq_negative_log {gold other : ℝ} (hg : 0 < gold) (ho : 0 ≤ other) :
    groupLoss gold other = -Real.log (gold / (gold + other)) := by
  have htotal : 0 < gold + other := by linarith
  unfold groupLoss
  rw [Real.log_div hg.ne' htotal.ne']
  ring

/-- Summing over two disjoint groups gives the eligible softmax denominator. -/
theorem groupLoss_eq_logsumexp {I : Type*} [DecidableEq I] (gold other : Finset I)
    (disjoint : Disjoint gold other) (score : I → ℝ) :
    Real.log (expMass (gold ∪ other) score) - Real.log (expMass gold score) =
      groupLoss (expMass gold score) (expMass other score) := by
  simp [groupLoss, expMass, Finset.sum_union disjoint]

/-- A common shift to the gold logits multiplies exactly their exponential mass. -/
theorem expMass_shift {I : Type*} (s : Finset I) (score : I → ℝ) (u : ℝ) :
    expMass s (fun i => u + score i) = Real.exp u * expMass s score := by
  simp [expMass, Real.exp_add, Finset.mul_sum]

/-- The derivative along a shared shift of the gold logits is the negative non-gold fraction. -/
theorem groupLoss_shift_derivative {gold other : ℝ} (hg : 0 < gold) (ho : 0 ≤ other) (u : ℝ) :
    HasDerivAt (fun x => groupLoss (Real.exp x * gold) other)
      (-other / (Real.exp u * gold + other)) u := by
  have hp : 0 < Real.exp u * gold := mul_pos (Real.exp_pos u) hg
  have ht : 0 < Real.exp u * gold + other := by linarith
  have hgold := (Real.hasDerivAt_exp u).mul_const gold
  have htotal := hgold.add_const other
  have p := (Real.hasDerivAt_log hp.ne').comp u hgold
  have z := (Real.hasDerivAt_log ht.ne').comp u htotal
  unfold groupLoss
  convert z.sub p using 1
  field_simp [hp.ne', ht.ne']
  ring

/-- Direct supervision has a strict descent direction even when an eligible gold block is omitted. -/
theorem groupLoss_shift_strict {gold other : ℝ} (hg : 0 < gold) (ho : 0 < other) (u : ℝ) :
    deriv (fun x => groupLoss (Real.exp x * gold) other) u < 0 := by
  rw [(groupLoss_shift_derivative hg ho.le u).deriv]
  exact div_neg_of_neg_of_pos (neg_neg_of_pos ho) (add_pos (mul_pos (Real.exp_pos u) hg) ho)

/-- Constant-step descent on the isolated common gold offset increases at every update. -/
theorem grouped_descent_step_increases {gold other η : ℝ} (hg : 0 < gold) (ho : 0 < other)
    (hη : 0 < η) (u : ℝ) : u < u + η * other / (Real.exp u * gold + other) := by
  exact lt_add_of_pos_right _ (div_pos (mul_pos hη ho) (add_pos (mul_pos (Real.exp_pos _) hg) ho))

/-- With fixed gold and non-gold masses, isolated constant-step descent exceeds every finite offset. -/
theorem grouped_descent_unbounded {gold other η : ℝ} (hg : 0 < gold) (ho : 0 < other)
    (hη : 0 < η) (u : ℕ → ℝ)
    (step : ∀ n, u (n+1) = u n + η * other / (Real.exp (u n) * gold + other)) :
    ∀ bound : ℝ, ∃ n, bound < u n := by
  intro bound
  by_contra! bounded
  let increment := η * other / (Real.exp bound * gold + other)
  have hi : 0 < increment := by dsimp [increment]; positivity
  have lower : ∀ n : ℕ, u 0 + (n : ℝ) * increment ≤ u n := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      have add_lower : increment ≤ η * other / (Real.exp (u n) * gold + other) := by
        unfold increment
        apply div_le_div_of_nonneg_left (mul_pos hη ho).le (by positivity)
        exact add_le_add_right (mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (bounded n)) hg.le) other
      rw [Nat.cast_succ, step n]
      linarith
  obtain ⟨n, hn⟩ := exists_nat_gt ((bound - u 0) / increment)
  have cross := (div_lt_iff₀ hi).mp hn
  linarith [lower n, bounded n]

/-- For finite candidate groups, isolated descent eventually ranks every gold logit above every other logit. -/
theorem grouped_descent_separates_candidates {I : Type*} (gold other : Finset I)
    (score : I → ℝ) (u : ℕ → ℝ) {η : ℝ} (hη : 0 < η)
    (hgold : gold.Nonempty) (hother : other.Nonempty)
    (step : ∀ n, u (n+1) = u n + η * expMass other score /
      (Real.exp (u n) * expMass gold score + expMass other score)) :
    ∃ n, ∀ i ∈ gold, ∀ j ∈ other, score j < score i + u n := by
  let bound := (∑ i ∈ gold, |score i|) + ∑ j ∈ other, |score j|
  obtain ⟨n, hn⟩ := grouped_descent_unbounded (expMass_positive gold hgold score)
    (expMass_positive other hother score) hη u step bound
  refine ⟨n, ?_⟩
  intro i hi j hj
  have hg : |score i| ≤ ∑ k ∈ gold, |score k| :=
    Finset.single_le_sum (fun k _ => abs_nonneg (score k)) hi
  have ho : |score j| ≤ ∑ k ∈ other, |score k| :=
    Finset.single_le_sum (fun k _ => abs_nonneg (score k)) hj
  dsimp [bound] at hn
  linarith [neg_abs_le (score i), le_abs_self (score j)]

/-- The normalized read with a fixed shortlist is independent of scores at omitted keys. -/
theorem retained_read_ignores_omitted {I V : Type*} (keep : Finset I)
    (read : (↑keep → ℝ) → V) {l r : I → ℝ} (same : ∀ i ∈ keep, l i = r i) :
    read (fun i => l i.val) = read (fun i => r i.val) := by
  apply congrArg read
  funext i
  exact same _ i.property

end KAM.RouteSupervision
