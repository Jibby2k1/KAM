import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.TrainNullFixedWidth

open scoped BigOperators

variable {Q K C : Type*} [Fintype Q] [Fintype K] [Fintype C] [DecidableEq C]

def dot {X : Type*} [Fintype X] (x y : X → ℝ) : ℝ := ∑ i, x i * y i

theorem dot_add_scaled {X : Type*} [Fintype X] (u p q : X → ℝ) (t : ℝ) :
    dot (fun i => u i + t * p i) q = dot u q + t * dot p q := by
  unfold dot
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

def score (u : C → Q → ℝ) (v : C → K → ℝ) (q : Q → ℝ) (k : K → ℝ) : ℝ :=
  ∑ j, dot (u j) q * dot (v j) k

def shift (u : C → Q → ℝ) (j : C) (p : Q → ℝ) (t : ℝ) : C → Q → ℝ :=
  fun i x => u i x + if i = j then t * p x else 0

def residual (u : C → Q → ℝ) (v : C → K → ℝ) : Matrix Q K ℝ :=
  (Matrix.of (fun i j => u j i) : Matrix Q C ℝ) *
    (Matrix.of (fun j k => v j k) : Matrix C K ℝ)

omit [Fintype Q] [DecidableEq C] in
theorem residual_rank_at_most_width (u : C → Q → ℝ) (v : C → K → ℝ) :
    (residual u v).rank ≤ Fintype.card C := by
  unfold residual
  exact (Matrix.rank_mul_le_left (Matrix.of (fun i j => u j i) : Matrix Q C ℝ) _).trans
    (Matrix.rank_le_card_width _)

omit [DecidableEq C] in
theorem score_is_residual_bilinear (u : C → Q → ℝ) (v : C → K → ℝ) (q : Q → ℝ) (k : K → ℝ) :
    score u v q k = dot q (Matrix.mulVec (residual u v) k) := by
  change score u v q k = dotProduct q (Matrix.mulVec (residual u v) k)
  rw [residual, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec]
  unfold score dotProduct
  apply Finset.sum_congr rfl
  intro j _
  have left : (Matrix.vecMul q (Matrix.of (fun i j => u j i) : Matrix Q C ℝ)) j = dot (u j) q := by
    unfold Matrix.vecMul dot dotProduct
    apply Finset.sum_congr rfl
    intro i _
    exact mul_comm _ _
  rw [left]
  rfl

theorem score_shift (u : C → Q → ℝ) (v : C → K → ℝ) (j : C)
    (p q : Q → ℝ) (k : K → ℝ) (t : ℝ) :
    score (shift u j p t) v q k = score u v q k + t * (dot p q * dot (v j) k) := by
  have coordinate (i : C) :
      dot (shift u j p t i) q * dot (v i) k =
        dot (u i) q * dot (v i) k + if i = j then t * (dot p q * dot (v j) k) else 0 := by
    by_cases eq : i = j
    · subst i
      have changed : shift u j p t j = fun x => u j x + t * p x := by
        funext x
        unfold shift
        exact congrArg (u j x + ·) (if_pos rfl)
      rw [changed, dot_add_scaled, if_pos rfl]
      ring
    · have same : shift u j p t i = u i := by
        funext x
        unfold shift
        rw [if_neg eq, add_zero]
      rw [same, if_neg eq, add_zero]
  unfold score
  rw [Finset.sum_congr rfl (fun i _ => coordinate i), Finset.sum_add_distrib]
  simp

def keyMargin (u : C → Q → ℝ) (v : C → K → ℝ) (q : Q → ℝ) (x y : K → ℝ) : ℝ :=
  score u v q x - score u v q y

def pairDirection (u : C → Q → ℝ) (v : C → K → ℝ) (a b : Q → ℝ) (x y : K → ℝ) : ℝ :=
  keyMargin u v a x y - keyMargin u v b x y

def pairCenter (u : C → Q → ℝ) (v : C → K → ℝ) (a b : Q → ℝ) (x y : K → ℝ) : ℝ :=
  keyMargin u v a x y + keyMargin u v b x y

def directionCoefficient (v : C → K → ℝ) (j : C) (p a b : Q → ℝ) (x y : K → ℝ) : ℝ :=
  (dot p a - dot p b) * (dot (v j) x - dot (v j) y)

theorem margin_shift (u : C → Q → ℝ) (v : C → K → ℝ) (j : C)
    (p q : Q → ℝ) (x y : K → ℝ) (t : ℝ) :
    keyMargin (shift u j p t) v q x y = keyMargin u v q x y +
      t * (dot p q * (dot (v j) x - dot (v j) y)) := by
  unfold keyMargin
  repeat rw [score_shift]
  ring

theorem direction_shift (u : C → Q → ℝ) (v : C → K → ℝ) (j : C)
    (p a b : Q → ℝ) (x y : K → ℝ) (t : ℝ) :
    pairDirection (shift u j p t) v a b x y =
      pairDirection u v a b x y + t * directionCoefficient v j p a b x y := by
  unfold pairDirection keyMargin directionCoefficient
  repeat rw [score_shift]
  ring

theorem center_shift (u : C → Q → ℝ) (v : C → K → ℝ) (j : C)
    (p a b : Q → ℝ) (x y : K → ℝ) (t : ℝ) :
    pairCenter (shift u j p t) v a b x y = pairCenter u v a b x y +
      t * ((dot p a + dot p b) * (dot (v j) x - dot (v j) y)) := by
  unfold pairCenter keyMargin
  repeat rw [score_shift]
  ring

theorem fixed_query_scores (u : C → Q → ℝ) (v : C → K → ℝ) (j : C)
    (p q : Q → ℝ) (h : dot p q = 0) (t : ℝ) (k : K → ℝ) :
    score (shift u j p t) v q k = score u v q k := by
  rw [score_shift, h, zero_mul, mul_zero, add_zero]

theorem fixed_pair_directions (u : C → Q → ℝ) (v : C → K → ℝ) (j : C)
    (p a b : Q → ℝ) (h : dot p a = dot p b) (t : ℝ) (x y : K → ℝ) :
    pairDirection (shift u j p t) v a b x y = pairDirection u v a b x y := by
  rw [direction_shift, directionCoefficient, h, sub_self, zero_mul, mul_zero, add_zero]

theorem invariant_direction_iff (u : C → Q → ℝ) (v : C → K → ℝ) (j : C)
    (p a b : Q → ℝ) (x y : K → ℝ) :
    (∀ t, pairDirection (shift u j p t) v a b x y = pairDirection u v a b x y) ↔
      directionCoefficient v j p a b x y = 0 := by
  constructor
  · intro all_t
    specialize all_t 1
    rw [direction_shift, one_mul] at all_t
    linarith
  · intro h t
    rw [direction_shift, h, mul_zero, add_zero]

theorem every_held_direction_at_fixed_width (u : C → Q → ℝ) (v : C → K → ℝ) (j : C)
    (p a b : Q → ℝ) (x y : K → ℝ) (c : ℝ)
    (h : directionCoefficient v j p a b x y ≠ 0) :
    ∃ t, pairDirection (shift u j p t) v a b x y = c ∧
      (residual (shift u j p t) v).rank ≤ Fintype.card C := by
  refine ⟨(c - pairDirection u v a b x y) / directionCoefficient v j p a b x y, ?_,
    residual_rank_at_most_width _ _⟩
  rw [direction_shift, div_mul_cancel₀ _ h]
  ring

theorem exact_training_direction_and_any_held {I : Type*}
    (u : C → Q → ℝ) (v : C → K → ℝ) (j : C) (p a b : Q → ℝ) (x y : K → ℝ)
    (trainA trainB : I → Q → ℝ) (same : ∀ i, dot p (trainA i) = dot p (trainB i))
    (nonzero : directionCoefficient v j p a b x y ≠ 0) (target : ℝ) :
    ∃ t, (∀ i left right, pairDirection (shift u j p t) v (trainA i) (trainB i) left right =
      pairDirection u v (trainA i) (trainB i) left right) ∧
    pairDirection (shift u j p t) v a b x y = target ∧
    (residual (shift u j p t) v).rank ≤ Fintype.card C := by
  obtain ⟨t, held, rank⟩ := every_held_direction_at_fixed_width u v j p a b x y target nonzero
  exact ⟨t, fun i left right => fixed_pair_directions u v j p (trainA i) (trainB i)
    (same i) t left right, held, rank⟩

theorem exact_all_training_scores_and_any_held {I : Type*}
    (u : C → Q → ℝ) (v : C → K → ℝ) (j : C) (p a b : Q → ℝ) (x y : K → ℝ)
    (train : I → Q → ℝ) (null : ∀ i, dot p (train i) = 0)
    (nonzero : directionCoefficient v j p a b x y ≠ 0) (target : ℝ) :
    ∃ t, (∀ i k, score (shift u j p t) v (train i) k = score u v (train i) k) ∧
    pairDirection (shift u j p t) v a b x y = target ∧
    (residual (shift u j p t) v).rank ≤ Fintype.card C := by
  obtain ⟨t, held, rank⟩ := every_held_direction_at_fixed_width u v j p a b x y target nonzero
  exact ⟨t, fun i k => fixed_query_scores u v j p (train i) (null i) t k, held, rank⟩

end KAM.TrainNullFixedWidth
