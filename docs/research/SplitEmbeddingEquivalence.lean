import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic.Abel

namespace SplitEmbeddingEquivalence

/-- A two-sided table pair is a one-sided input correction about the output table. -/
theorem split_to_input {G : Type*} [AddCommGroup G] (e a b : G) :
    (e + a, e + b) = ((e + b) + (a - b), e + b) := by
  congr 1
  abel

/-- A two-sided table pair is a one-sided output correction about the input table. -/
theorem split_to_output {G : Type*} [AddCommGroup G] (e a b : G) :
    (e + a, e + b) = (e + a, (e + a) + (b - a)) := by
  congr 1
  abel

/-- Decomposing a one-sided output correction into two pieces gives a split pair. -/
theorem output_to_split {G : Type*} [AddCommGroup G] (e a b : G) :
    (e, e + (a + b)) = ((e + a) - a, (e + a) + b) := by
  have left : e = (e + a) - a := by abel
  have right : e + (a + b) = (e + a) + b := by abel
  exact Prod.ext left right

/-- The input-side construction uses the same decomposition with table roles exchanged. -/
theorem input_to_split {G : Type*} [AddCommGroup G] (e a b : G) :
    (e + (a + b), e) = ((e + a) + b, (e + a) - a) := by
  have left : e + (a + b) = (e + a) + b := by abel
  have right : e = (e + a) - a := by abel
  exact Prod.ext left right

end SplitEmbeddingEquivalence

#print axioms SplitEmbeddingEquivalence.split_to_input
#print axioms SplitEmbeddingEquivalence.split_to_output
#print axioms SplitEmbeddingEquivalence.output_to_split
#print axioms SplitEmbeddingEquivalence.input_to_split
