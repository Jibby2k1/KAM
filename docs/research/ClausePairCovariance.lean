import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
## Two-clause covariance and partner reassignment

The two real-valued matchers score the same two clause positions. The
covariance uses equal weight for each position. The symmetry claim concerns
scorers which receive only independent, swap-invariant summaries of the two
matchers. It makes no assumption about what a contextual encoder can carry.
-/

namespace KAM.ClausePairCovariance

noncomputable def centeredPair (x₁ x₂ : ℝ) : ℝ × ℝ :=
  let mean := (x₁ + x₂) / 2
  (x₁ - mean, x₂ - mean)

noncomputable def dotPair (x y : ℝ × ℝ) : ℝ :=
  x.1 * y.1 + x.2 * y.2

/-- Mean product of the two centered matchers, at their original partner positions. -/
noncomputable def covariance (a₁ a₂ b₁ b₂ : ℝ) : ℝ :=
  let a := centeredPair a₁ a₂
  let b := centeredPair b₁ b₂
  (a.1 * b.1 + a.2 * b.2) / 2

/-- A two-coordinate dot read with centered inputs recovers the covariance. -/
theorem covariance_eq_centered_dot (a₁ a₂ b₁ b₂ : ℝ) :
    covariance a₁ a₂ b₁ b₂ = dotPair (centeredPair a₁ a₂) (centeredPair b₁ b₂) / 2 := by
  rfl

/-- The only two-clause degree of freedom is the product of the two within-matcher gaps. -/
theorem covariance_eq_difference_product (a₁ a₂ b₁ b₂ : ℝ) :
    covariance a₁ a₂ b₁ b₂ = (a₁ - a₂) * (b₁ - b₂) / 4 := by
  unfold covariance centeredPair
  ring

/-- Reordering the clauses jointly preserves their partner assignments. -/
theorem swap_both (a₁ a₂ b₁ b₂ : ℝ) :
    covariance a₂ a₁ b₂ b₁ = covariance a₁ a₂ b₁ b₂ := by
  simp only [covariance_eq_difference_product]
  ring

/-- Reassigning either matcher alone negates the covariance. -/
theorem swap_one (a₁ a₂ b₁ b₂ : ℝ) :
    covariance a₂ a₁ b₁ b₂ = -covariance a₁ a₂ b₁ b₂ ∧
      covariance a₁ a₂ b₂ b₁ = -covariance a₁ a₂ b₁ b₂ := by
  simp only [covariance_eq_difference_product]
  exact ⟨by ring, by ring⟩

/-- The matchers may each have a different common offset. -/
theorem add_matcher_offsets (a₁ a₂ b₁ b₂ α β : ℝ) :
    covariance (a₁ + α) (a₂ + α) (b₁ + β) (b₂ + β) = covariance a₁ a₂ b₁ b₂ := by
  simp only [covariance_eq_difference_product]
  ring

/-- Strict ranking after correction requires clearing the stock opposing margin.
This applies to the same base inputs with the aligned and crossed residuals. -/
theorem residual_wins_iff (a₁ a₂ b₁ b₂ coefficient aligned crossed : ℝ) :
    crossed + coefficient * covariance a₁ a₂ b₂ b₁ < aligned + coefficient * covariance a₁ a₂ b₁ b₂ ↔
      crossed - aligned < coefficient * (a₁ - a₂) * (b₁ - b₂) / 2 := by
  have hGap : (aligned + coefficient * covariance a₁ a₂ b₁ b₂) -
      (crossed + coefficient * covariance a₁ a₂ b₂ b₁) =
        coefficient * (a₁ - a₂) * (b₁ - b₂) / 2 - (crossed - aligned) := by
    rw [(swap_one a₁ a₂ b₁ b₂).2, covariance_eq_difference_product]
    ring
  rw [← sub_pos, hGap, sub_pos]

/-- A marginal summary cannot distinguish the two orders of one matcher. -/
def SymmetricMatcher {X : Type*} (matcher : ℝ → ℝ → X) : Prop :=
  ∀ a b, matcher a b = matcher b a

/-- Arbitrary pooling of the two independent summaries cannot observe a one-sided swap. -/
theorem marginal_pool_invariant {A B C : Type*} (first : ℝ → ℝ → A) (second : ℝ → ℝ → B)
    (pool : A → B → C) (ha : SymmetricMatcher first) (hb : SymmetricMatcher second)
    (a₁ a₂ b₁ b₂ : ℝ) :
    pool (first a₁ a₂) (second b₁ b₂) = pool (first a₂ a₁) (second b₁ b₂) ∧
      pool (first a₁ a₂) (second b₁ b₂) = pool (first a₁ a₂) (second b₂ b₁) :=
  ⟨congrArg (fun a => pool a (second b₁ b₂)) (ha a₁ a₂), congrArg (pool (first a₁ a₂)) (hb b₁ b₂)⟩

/-- Exact finite witness: the aligned and crossed records agree under any such
pool, but have opposite unit covariance. The pool's output type is arbitrary. -/
theorem marginal_pool_counterexample {A B C : Type*} (first : ℝ → ℝ → A) (second : ℝ → ℝ → B)
    (pool : A → B → C) (ha : SymmetricMatcher first) (hb : SymmetricMatcher second) :
    pool (first 1 (-1)) (second 1 (-1)) = pool (first 1 (-1)) (second (-1) 1) ∧
      covariance 1 (-1) 1 (-1) = 1 ∧ covariance 1 (-1) (-1) 1 = -1 := by
  exact ⟨(marginal_pool_invariant first second pool ha hb 1 (-1) 1 (-1)).2,
    by norm_num [covariance_eq_difference_product], by norm_num [covariance_eq_difference_product]⟩

#print axioms covariance_eq_centered_dot
#print axioms covariance_eq_difference_product
#print axioms swap_both
#print axioms swap_one
#print axioms add_matcher_offsets
#print axioms residual_wins_iff
#print axioms marginal_pool_invariant
#print axioms marginal_pool_counterexample

end KAM.ClausePairCovariance
