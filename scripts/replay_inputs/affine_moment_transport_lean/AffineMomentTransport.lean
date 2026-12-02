import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Exact gradient moment transport through a moving affine intercept

The same shift is applied to every retained historical covector.
First and second moments may have different weights. All second moments
and the mixed moment use a shared second-moment weighting.
-/

namespace KAM.AffineMomentTransport

open scoped BigOperators
noncomputable section

/-- A covector pairs identically with the same physical displacement
expressed in a shifted intercept coordinate. -/
theorem covector_pairing_for_shift (head bias μ dw db : ℝ) :
    head*dw+bias*db = (head-μ*bias)*dw+bias*(db+μ*dw) := by
  ring

variable {ι : Type*}

def weighted (s : Finset ι) (weight x : ι → ℝ) : ℝ :=
  ∑ i ∈ s, weight i*x i

theorem first_moment_shift (s : Finset ι) (weight h b : ι → ℝ) (μ : ℝ) :
    weighted s weight (fun i => h i-μ*b i) = weighted s weight h-μ*weighted s weight b := by
  unfold weighted
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem mixed_moment_shift (s : Finset ι) (weight h b : ι → ℝ) (μ : ℝ) :
    weighted s weight (fun i => (h i-μ*b i)*b i) =
      weighted s weight (fun i => h i*b i) - μ*weighted s weight (fun i => (b i)^2) := by
  unfold weighted
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem square_moment_shift (s : Finset ι) (weight h b : ι → ℝ) (μ : ℝ) :
    weighted s weight (fun i => (h i-μ*b i)^2) =
      weighted s weight (fun i => (h i)^2) -
        (2*μ)*weighted s weight (fun i => h i*b i) +
          μ^2*weighted s weight (fun i => (b i)^2) := by
  unfold weighted
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem shifted_square_nonnegative (s : Finset ι) (weight h b : ι → ℝ) (μ : ℝ)
    (positive : ∀ i ∈ s, 0 ≤ weight i) :
    0 ≤ weighted s weight (fun i => (h i)^2) -
      (2*μ)*weighted s weight (fun i => h i*b i) +
        μ^2*weighted s weight (fun i => (b i)^2) := by
  rw [← square_moment_shift]
  unfold weighted
  exact Finset.sum_nonneg (fun i hi => mul_nonneg (positive i hi) (sq_nonneg _))

structure Moments where
  headMean : ℝ
  biasMean : ℝ
  headSquare : ℝ
  mixed : ℝ
  biasSquare : ℝ

def fromHistory (s : Finset ι) (first second h b : ι → ℝ) : Moments :=
  ⟨weighted s first h, weighted s first b, weighted s second (fun i => (h i)^2),
    weighted s second (fun i => h i*b i), weighted s second (fun i => (b i)^2)⟩

def transport (μ : ℝ) (m : Moments) : Moments :=
  ⟨m.headMean-μ*m.biasMean, m.biasMean,
    m.headSquare-(2*μ)*m.mixed+μ^2*m.biasSquare,
    m.mixed-μ*m.biasSquare, m.biasSquare⟩

theorem transport_replays_history (s : Finset ι) (first second h b : ι → ℝ) (μ : ℝ) :
    transport μ (fromHistory s first second h b) =
      fromHistory s first second (fun i => h i-μ*b i) b := by
  unfold transport fromHistory
  simp only [first_moment_shift, square_moment_shift, mixed_moment_shift]

theorem transport_zero (m : Moments) : transport 0 m = m := by
  cases m
  simp [transport]

theorem transport_composition (m : Moments) (μ δ : ℝ) :
    transport δ (transport μ m) = transport (μ+δ) m := by
  cases m
  simp only [transport, Moments.mk.injEq, eq_self, true_and, and_true]
  exact ⟨by ring, by ring, by ring⟩

theorem transport_reversible (m : Moments) (μ : ℝ) :
    transport (-μ) (transport μ m) = m := by
  rw [transport_composition, add_neg_cancel, transport_zero]

/-- The scalar pair raw second-moment determinant is preserved by the shear. -/
theorem second_moment_determinant_invariant (m : Moments) (μ : ℝ) :
    (transport μ m).headSquare*(transport μ m).biasSquare-(transport μ m).mixed^2 =
      m.headSquare*m.biasSquare-m.mixed^2 := by
  unfold transport
  ring

def blend (α β : ℝ) (old fresh : Moments) : Moments :=
  ⟨α*old.headMean+(1-α)*fresh.headMean, α*old.biasMean+(1-α)*fresh.biasMean,
    β*old.headSquare+(1-β)*fresh.headSquare, β*old.mixed+(1-β)*fresh.mixed,
    β*old.biasSquare+(1-β)*fresh.biasSquare⟩

/-- A shared coordinate shift commutes with arithmetic first/second EMA blending. -/
theorem transport_commutes_with_blend (old fresh : Moments) (α β μ : ℝ) :
    transport μ (blend α β old fresh) = blend α β (transport μ old) (transport μ fresh) := by
  simp only [transport, blend, Moments.mk.injEq, eq_self, true_and, and_true]
  exact ⟨by ring, by ring, by ring⟩

def balanced (i : Fin 2) : ℝ := if i = 0 then 1 else -1

def uniform (_ : Fin 2) : ℝ := 1/2

/-- The two histories have equal first moments and equal diagonal seconds,
but the hidden mixed moment changes the transported square. -/
theorem same_diagonals_need_distinct_transported_squares :
    let positive := fromHistory Finset.univ uniform uniform balanced balanced
    let negative := fromHistory Finset.univ uniform uniform balanced (fun i => -balanced i)
    positive.headMean = negative.headMean ∧ positive.biasMean = negative.biasMean ∧
    positive.headSquare = negative.headSquare ∧ positive.biasSquare = negative.biasSquare ∧
    positive.mixed = 1 ∧ negative.mixed = -1 ∧
    (transport 1 positive).headSquare = 0 ∧ (transport 1 negative).headSquare = 4 := by
  norm_num [fromHistory, transport, weighted, uniform, balanced, Fin.sum_univ_two]

end

end KAM.AffineMomentTransport
