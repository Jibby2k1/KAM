import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A log-loss diagnostic for four edited histories with a common finite label set. -/

noncomputable section
open Real
namespace EditInteraction
variable {n : ℕ} [NeZero n]

abbrev Scores (n : ℕ) := Fin n → ℝ

def additive (a b ab : Scores n) : Scores n := fun k => a k + b k - ab k

def mixed (o a b ab : Scores n) : Scores n := fun k => o k - additive a b ab k

def mass (z : Scores n) := ∑ k, exp (z k)

def prob (z : Scores n) : Scores n := fun k => exp (z k) / mass z

def kl (p q : Scores n) := ∑ k, p k * (log (p k) - log (q k))

/-- NLL(additive) minus NLL(native), evaluated at the original target. -/
def gain (o a b ab : Scores n) (y : Fin n) :=
  log (prob o y) - log (prob (additive a b ab) y)

theorem mass_pos (z : Scores n) : 0 < mass z :=
  Finset.sum_pos (fun _ _ => exp_pos _) Finset.univ_nonempty

theorem prob_pos (z : Scores n) (i : Fin n) : 0 < prob z i :=
  div_pos (exp_pos _) (mass_pos z)

theorem total (z : Scores n) : ∑ i, prob z i = 1 := by
  unfold prob
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul]
  exact mul_inv_cancel₀ (mass_pos z).ne'

theorem log_prob (z : Scores n) (i : Fin n) :
    log (prob z i) = z i - log (mass z) := by
  rw [prob, log_div (exp_pos _).ne' (mass_pos z).ne', log_exp]

omit [NeZero n] in
/-- Gibbs' inequality for positive probability vectors. -/
theorem kl_nonneg (p q : Scores n)
    (hp : ∀ k, 0 < p k) (hq : ∀ k, 0 < q k)
    (sp : ∑ k, p k = 1) (sq : ∑ k, q k = 1) : 0 ≤ kl p q := by
  calc
    0 = ∑ k, (p k - q k) := by rw [Finset.sum_sub_distrib, sp, sq, sub_self]
    _ ≤ _ := by
      apply Finset.sum_le_sum
      intro k _
      have h := log_le_sub_one_of_pos (div_pos (hq k) (hp k))
      rw [log_div (hq k).ne' (hp k).ne'] at h
      have hh := mul_le_mul_of_nonneg_left h (hp k).le
      rw [mul_sub (p k) (q k / p k), mul_div_cancel₀ _ (hp k).ne'] at hh
      linarith

theorem shift (o a b ab : Scores n) (y : Fin n) :
    gain o a b ab y = mixed o a b ab y -
      (log (mass o) - log (mass (additive a b ab))) := by
  rw [gain, log_prob, log_prob, mixed]
  ring

theorem log_odds_change (o a b ab : Scores n) (i j : Fin n) :
    gain o a b ab i - gain o a b ab j =
      mixed o a b ab i - mixed o a b ab j := by
  rw [shift, shift]
  ring

omit [NeZero n] in
/-- The mixed term vanishes for arbitrary vector effects of the two edits separately. -/
theorem no_interaction (z s t : Scores n) :
    mixed z (z+s) (z+t) (z+s+t) = 0 := by
  funext k
  simp only [mixed, additive, Pi.add_apply, Pi.zero_apply]
  ring

/-- Native and reconstructed probabilities agree exactly iff the mixed logits are constant. -/
theorem invisible (o a b ab : Scores n) :
    prob o = prob (additive a b ab) ↔
      ∃ c : ℝ, ∀ k, mixed o a b ab k = c := by
  constructor
  · intro h
    refine ⟨log (mass o) - log (mass (additive a b ab)), fun k => ?_⟩
    apply sub_eq_zero.mp
    rw [← shift, gain, h, sub_self]
  · rintro ⟨c, hc⟩
    have he (k : Fin n) : exp (o k) = exp (additive a b ab k) * exp c := by
      rw [← exp_add, add_comm, ← sub_eq_iff_eq_add.mp (hc k)]
    have hm : mass o = mass (additive a b ab) * exp c := by
      unfold mass
      simp_rw [he]
      rw [Finset.sum_mul]
    funext k
    rw [prob, prob, he, hm, mul_div_mul_right _ _ (exp_pos c).ne']

omit [NeZero n] in
theorem expected_gain (o a b ab q : Scores n) :
    ∑ k, q k * gain o a b ab k =
      kl q (prob (additive a b ab)) - kl q (prob o) := by
  rw [kl, kl, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro k _
  rw [gain]
  ring

theorem restore (o a b ab : Scores n) (y : Fin n) :
    gain o a b ab y =
      (mixed o a b ab y - ∑ k, prob (additive a b ab) k * mixed o a b ab k) -
      kl (prob (additive a b ab)) (prob o) := by
  let q := prob (additive a b ab)
  have h := expected_gain o a b ab q
  have e : kl q (prob (additive a b ab)) = 0 := by simp [kl, q]
  rw [e, zero_sub] at h
  simp_rw [shift, mul_sub _ (mixed _ _ _ _ _)] at h
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, show ∑ k, q k = 1 from total _] at h
  rw [shift]
  dsimp [q] at h
  linarith

theorem gain_upper (o a b ab : Scores n) (y : Fin n) :
    gain o a b ab y ≤
      mixed o a b ab y - ∑ k, prob (additive a b ab) k * mixed o a b ab k := by
  rw [restore]
  exact sub_le_self _ (kl_nonneg _ _ (prob_pos _) (prob_pos _) (total _) (total _))

/-- At fixed logits, with the native forecast as the target distribution. -/
theorem native_gain (o a b ab : Scores n) :
    0 ≤ ∑ k, prob o k * gain o a b ab k := by
  rw [expected_gain, show kl (prob o) (prob o) = 0 by simp [kl], sub_zero]
  exact kl_nonneg _ _ (prob_pos _) (prob_pos _) (total _) (total _)

/-- At exactly the same logits, with the additive forecast as the target distribution. -/
theorem additive_gain (o a b ab : Scores n) :
    ∑ k, prob (additive a b ab) k * gain o a b ab k ≤ 0 := by
  rw [expected_gain, show kl (prob (additive a b ab)) (prob (additive a b ab)) = 0
    by simp [kl], zero_sub]
  exact neg_nonpos.mpr (kl_nonneg _ _ (prob_pos _) (prob_pos _) (total _) (total _))

omit [NeZero n] in
theorem some_larger (p q : Scores n) (sp : ∑ k, p k = 1) (sq : ∑ k, q k = 1)
    (different : p ≠ q) : ∃ i, p i < q i := by
  by_contra no
  have h (i : Fin n) : q i ≤ p i := le_of_not_gt (fun hi => no ⟨i, hi⟩)
  apply different
  funext i
  apply le_antisymm _ (h i)
  by_contra hi
  have impossible : (∑ k, q k) < ∑ k, p k :=
    Finset.sum_lt_sum (fun k _ => h k)
      ⟨i, Finset.mem_univ _, lt_of_not_ge hi⟩
  rw [sp, sq] at impossible
  exact (lt_irrefl _ impossible)

/-- An interaction visible to the predictive distribution helps some possible
targets strictly and harms others strictly, evaluated at the very same history. -/
theorem both_signs (o a b ab : Scores n)
    (visible : ¬ ∃ c : ℝ, ∀ k, mixed o a b ab k = c) :
    (∃ i, 0 < gain o a b ab i) ∧ (∃ j, gain o a b ab j < 0) := by
  have h : prob o ≠ prob (additive a b ab) :=
    fun eq => visible ((invisible o a b ab).mp eq)
  obtain ⟨i, hi⟩ := some_larger _ _ (total _) (total _) h.symm
  obtain ⟨j, hj⟩ := some_larger _ _ (total _) (total _) h
  exact ⟨⟨i, sub_pos.mpr (log_lt_log (prob_pos _ _) hi)⟩,
         ⟨j, sub_neg.mpr (log_lt_log (prob_pos _ _) hj)⟩⟩
end EditInteraction
#print axioms EditInteraction.mass_pos
#print axioms EditInteraction.prob_pos
#print axioms EditInteraction.total
#print axioms EditInteraction.log_prob
#print axioms EditInteraction.kl_nonneg
#print axioms EditInteraction.shift
#print axioms EditInteraction.log_odds_change
#print axioms EditInteraction.no_interaction
#print axioms EditInteraction.invisible
#print axioms EditInteraction.expected_gain
#print axioms EditInteraction.restore
#print axioms EditInteraction.gain_upper
#print axioms EditInteraction.native_gain
#print axioms EditInteraction.additive_gain
#print axioms EditInteraction.some_larger
#print axioms EditInteraction.both_signs
