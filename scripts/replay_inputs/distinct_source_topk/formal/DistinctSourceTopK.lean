import Mathlib.Analysis.Calculus.FDeriv.Const
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-!
Exact replica normalization and the score-gradient failure when all selected
physical slots have the same payload. The selector works in group coordinates
and may apply any deterministic tie rule fixed independently of replication.
-/

namespace KAM.DistinctSourceTopK

noncomputable def meanMass (n : ℕ) (score : ℝ) : ℝ :=
  ((n : ℝ) * Real.exp score) / (n : ℝ)

theorem meanMass_replicated (n : ℕ) (nonzero : n ≠ 0) (score : ℝ) :
    meanMass n score = Real.exp score := by
  have nz : (n : ℝ) ≠ 0 := by exact_mod_cast nonzero
  unfold meanMass
  field_simp [nz]

theorem effectiveLogit_replicated (n : ℕ) (nonzero : n ≠ 0) (score : ℝ) :
    Real.log (meanMass n score) = score := by
  rw [meanMass_replicated n nonzero score, Real.log_exp]

noncomputable def replicaScores {G : Type*} (count : G → ℕ) (score : G → ℝ) : G → ℝ :=
  fun g => Real.log (meanMass (count g) (score g))

/-- Any fixed deterministic selection, including top-k with a fixed tie order,
sees the same scores after independently replicating each exact-copy group. -/
theorem group_selection_invariant {G O : Type*} (select : (G → ℝ) → O)
    (count alternate : G → ℕ) (first : ∀ g, count g ≠ 0) (second : ∀ g, alternate g ≠ 0)
    (score : G → ℝ) : select (replicaScores count score) = select (replicaScores alternate score) := by
  have same : replicaScores count score = replicaScores alternate score := by
    funext g
    exact (effectiveLogit_replicated _ (first g) _).trans (effectiveLogit_replicated _ (second g) _).symm
  rw [same]

/-- If at least `k` strictly higher-scoring copies of the same source compete
for `k` slots, every slot in any valid top-k selection is one of those copies. -/
theorem topk_all_from_strict_group {I : Type*} [DecidableEq I] (selected copies : Finset I) (k : ℕ)
    (selected_size : selected.card = k) (copies_size : k ≤ copies.card) (score : I → ℝ)
    (topk : ∀ i ∈ selected, ∀ j ∉ selected, score j ≤ score i)
    (copies_ahead : ∀ i ∈ copies, ∀ j ∉ copies, score j < score i) :
    selected ⊆ copies := by
  by_contra outside
  obtain ⟨i, selected_i, outside_i⟩ := Finset.not_subset.mp outside
  have missing : ¬ copies ⊆ selected := by
    intro all_copies
    have equal : copies = selected :=
      Finset.eq_of_subset_of_card_le all_copies (selected_size.trans_le copies_size)
    exact outside_i (equal.symm ▸ selected_i)
  obtain ⟨j, copy_j, missed_j⟩ := Finset.not_subset.mp missing
  exact (not_lt_of_ge (topk i selected_i j missed_j)) (copies_ahead j copy_j i outside_i)

/-- The entire selected read in canonical group coordinates is unchanged
under two replicate inventories, including the fixed selection and weights. -/
theorem full_group_read_invariant {G A : Type*}
    (select : (G → ℝ) → Finset G)
    (read : Finset G → (G → ℝ) → (G → A) → A)
    (count alternate : G → ℕ) (first : ∀ g, count g ≠ 0) (second : ∀ g, alternate g ≠ 0)
    (score : G → ℝ) (payload : G → A) :
    read (select (replicaScores count score)) (replicaScores count score) payload =
      read (select (replicaScores alternate score)) (replicaScores alternate score) payload := by
  exact group_selection_invariant (fun logits => read (select logits) logits payload)
    count alternate first second score

/-- Observable divergence is unchanged by replication after any fixed
prediction map of the count-normalized grouped read. -/
theorem observable_divergence_invariant {G A P R : Type*}
    (select : (G → ℝ) → Finset G)
    (read : Finset G → (G → ℝ) → (G → A) → A) (predict : A → P)
    (divergence : P → P → R) (reference : P)
    (count alternate : G → ℕ) (first : ∀ g, count g ≠ 0) (second : ∀ g, alternate g ≠ 0)
    (score : G → ℝ) (payload : G → A) :
    divergence reference
      (predict (read (select (replicaScores count score)) (replicaScores count score) payload)) =
    divergence reference
      (predict (read (select (replicaScores alternate score))
        (replicaScores alternate score) payload)) := by
  rw [full_group_read_invariant select read count alternate first second score payload]

/-- Count-neutral logits preserve a strict group order when score errors in
the two groups cannot close the original margin. -/
theorem robust_group_order (oldA oldB newA newB errorA errorB : ℝ)
    (lower : oldA - errorA ≤ newA) (upper : newB ≤ oldB + errorB)
    (margin : errorA + errorB < oldA - oldB) :
    newB < newA := by linarith

noncomputable def restrictedRead {I : Type*} (active : Finset I) (scores : I → ℝ)
    (value : ℝ) : ℝ :=
  (∑ i ∈ active, Real.exp (scores i) * value) / (∑ i ∈ active, Real.exp (scores i))

/-- With a nonempty, fixed support of equal payloads, softmax weights cannot
affect the output at this projection, even if the score shifts are unequal. -/
theorem all_values_equal_read {I : Type*} (active : Finset I) (nonempty : active.Nonempty)
    (score : I → ℝ) (value : ℝ) : restrictedRead active score value = value := by
  have denom : (∑ i ∈ active, Real.exp (score i)) ≠ 0 :=
    (Finset.sum_pos (fun i _ => Real.exp_pos (score i)) nonempty).ne'
  unfold restrictedRead
  rw [← Finset.sum_mul]
  field_simp [denom]

theorem all_values_equal_zero_score_gradient {I E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (active : Finset I) (nonempty : active.Nonempty) (score : E → I → ℝ) (value : ℝ) (point : E) :
    HasFDerivAt (fun t => restrictedRead active (score t) value) (0 : E →L[ℝ] ℝ) point := by
  have function_eq : (fun t => restrictedRead active (score t) value) = fun _ : E => value := by
    funext t
    exact all_values_equal_read active nonempty (score t) value
  rw [function_eq]
  exact hasFDerivAt_const value point

/-- Even when the gold singleton ranks first, the three selected copies of
a runner-up foil can still get greater total softmax mass. -/
theorem runner_up_three_copies_win (gold foil : ℝ)
    (margin : gold - foil < Real.log 3) :
    Real.exp gold < 3 * Real.exp foil := by
  have pos : 0 < (3 : ℝ) := by norm_num
  have t := Real.exp_lt_exp.mpr margin
  rw [Real.exp_sub, Real.exp_log pos] at t
  exact (div_lt_iff₀ (Real.exp_pos _)).mp t

end KAM.DistinctSourceTopK

#print axioms KAM.DistinctSourceTopK.meanMass_replicated
#print axioms KAM.DistinctSourceTopK.effectiveLogit_replicated
#print axioms KAM.DistinctSourceTopK.group_selection_invariant
#print axioms KAM.DistinctSourceTopK.topk_all_from_strict_group
#print axioms KAM.DistinctSourceTopK.full_group_read_invariant
#print axioms KAM.DistinctSourceTopK.observable_divergence_invariant
#print axioms KAM.DistinctSourceTopK.robust_group_order
#print axioms KAM.DistinctSourceTopK.all_values_equal_read
#print axioms KAM.DistinctSourceTopK.all_values_equal_zero_score_gradient
#print axioms KAM.DistinctSourceTopK.runner_up_three_copies_win
