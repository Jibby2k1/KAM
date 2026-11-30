import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

/-!
### Exact recovery–cost trade-offs for an add-only abstention gate

`recoverable` lists native cases whose original answer did not abstain. `loss`
is the per-case supported-answer cost of issuing the marker, zero for native
cases. The guarantee conditions on the measured panel, scores and costs.
-/

namespace KAM.AbstentionFrontier

open scoped BigOperators

noncomputable def selected {I : Type*} (panel : Finset I) (score : I → ℝ) (cutoff : ℝ) :
    Finset I := by
  classical exact panel.filter fun i => cutoff ≤ score i

noncomputable def cost {I : Type*} (panel : Finset I) (score loss : I → ℝ) (cutoff : ℝ) : ℝ :=
  ∑ i ∈ selected panel score cutoff, loss i

theorem selected_subset_of_cutoff_le {I : Type*} (panel : Finset I) (score : I → ℝ)
    {wide narrow : ℝ} (h : wide ≤ narrow) :
    selected panel score narrow ⊆ selected panel score wide := by
  classical
  intro i hi
  simp only [selected, Finset.mem_filter] at hi ⊢
  exact ⟨hi.1, h.trans hi.2⟩

theorem higher_cutoff_cost_le {I : Type*} (panel : Finset I) (score loss : I → ℝ)
    {wide narrow : ℝ} (h : wide ≤ narrow) (nonneg : ∀ i, 0 ≤ loss i) :
    cost panel score loss narrow ≤ cost panel score loss wide := by
  classical
  exact Finset.sum_le_sum_of_subset_of_nonneg (selected_subset_of_cutoff_le panel score h)
    (fun i _ _ => nonneg i)

/-- The score of the kth recoverable case is the cheapest feasible cutoff.
    The strict count handles ties without choosing part of a score bucket. -/
theorem critical_cutoff_feasible_iff {I : Type*} (panel recoverable : Finset I)
    (score loss : I → ℝ) (target : ℕ) (boundary budget : ℝ)
    (nonneg : ∀ i, 0 ≤ loss i)
    (strict : (recoverable.filter fun i => boundary < score i).card < target)
    (weak : target ≤ (selected recoverable score boundary).card) :
    (∃ cutoff, target ≤ (selected recoverable score cutoff).card ∧
      cost panel score loss cutoff ≤ budget) ↔ cost panel score loss boundary ≤ budget := by
  classical
  constructor
  · rintro ⟨cutoff, hit, affordable⟩
    have ordered : cutoff ≤ boundary := by
      by_contra h
      have subset : selected recoverable score cutoff ⊆
          recoverable.filter (fun i => boundary < score i) := by
        intro i hi
        simp only [selected, Finset.mem_filter] at hi ⊢
        exact ⟨hi.1, (lt_of_not_ge h).trans_le hi.2⟩
      exact (not_lt_of_ge (hit.trans (Finset.card_le_card subset))) strict
    exact (higher_cutoff_cost_le panel score loss ordered nonneg).trans affordable
  · intro h
    exact ⟨boundary, weak, h⟩

/-- Strictly increasing rescaling leaves a threshold's action set unchanged. -/
theorem selected_strict_mono {I : Type*} (panel : Finset I) (score : I → ℝ)
    (transform : ℝ → ℝ) (monotone : StrictMono transform) (cutoff : ℝ) :
    selected panel (transform ∘ score) (transform cutoff) = selected panel score cutoff := by
  classical
  ext i
  simp [selected, monotone.le_iff_le]

/-- An affine lower certificate for every deterministic cutoff also holds for any mixture. -/
theorem mixture_cost_lower_bound {J : Type*} (policies : Finset J)
    (weight gain loss : J → ℝ) (slope intercept target : ℝ)
    (slope_nonneg : 0 ≤ slope) (weight_nonneg : ∀ i ∈ policies, 0 ≤ weight i)
    (total : ∑ i ∈ policies, weight i = 1)
    (line : ∀ i ∈ policies, slope * gain i + intercept ≤ loss i)
    (recovery : target ≤ ∑ i ∈ policies, weight i * gain i) :
    slope * target + intercept ≤ ∑ i ∈ policies, weight i * loss i := by
  calc
    slope * target + intercept
        ≤ slope * (∑ i ∈ policies, weight i * gain i) + intercept := by
          exact add_le_add_right (mul_le_mul_of_nonneg_left recovery slope_nonneg) intercept
    _ = ∑ i ∈ policies, weight i * (slope * gain i + intercept) := by
      symm
      calc
        (∑ i ∈ policies, weight i * (slope * gain i + intercept))
            = ∑ i ∈ policies, (slope * (weight i * gain i) + weight i * intercept) := by
              apply Finset.sum_congr rfl
              intro i _
              ring
        _ = _ := by rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, total, one_mul]
    _ ≤ ∑ i ∈ policies, weight i * loss i :=
      Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (line i hi) (weight_nonneg i hi)

/-- Mixing two points on the same supporting line attains equality. -/
theorem two_points_attain_line (x₀ x₁ y₀ y₁ slope intercept p : ℝ)
    (left : y₀ = slope * x₀ + intercept) (right : y₁ = slope * x₁ + intercept) :
    (1 - p) * y₀ + p * y₁ = slope * ((1 - p) * x₀ + p * x₁) + intercept := by
  rw [left, right]
  ring

def preserveRejection {Output : Type*} (rejects : Output → Bool) (baseline alternate : Output) :
    Output :=
  if rejects baseline then baseline else alternate

/-- Keeping baseline rejections preserves each individual rejection. -/
theorem preserve_rejection_keeps_baseline {Output : Type*} (rejects : Output → Bool)
    (baseline alternate : Output) (h : rejects baseline = true) :
    rejects (preserveRejection rejects baseline alternate) = true := by
  simp [preserveRejection, h]

/-- On any fixed set of native-null cases, guarding the baseline cannot reduce rejection count. -/
theorem preserve_rejection_count {Input Output : Type*} (native : Finset Input)
    (rejects : Output → Bool) (baseline alternate : Input → Output) :
    (∑ i ∈ native, if rejects (baseline i) then (1 : ℕ) else 0) ≤
      ∑ i ∈ native, if rejects (preserveRejection rejects (baseline i) (alternate i))
        then (1 : ℕ) else 0 := by
  apply Finset.sum_le_sum
  intro i _
  cases h : rejects (baseline i)
  · simp
  · simp [preserve_rejection_keeps_baseline rejects (baseline i) (alternate i) h]

end KAM.AbstentionFrontier
