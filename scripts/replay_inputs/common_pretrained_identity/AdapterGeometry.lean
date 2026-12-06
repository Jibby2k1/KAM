import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Data.Real.Basic

namespace AdapterGeometry

open Matrix

variable {d r : Type*}

/-- Only the intermediate adapter width can contribute to the rank of
    its effective residual write. -/
theorem effective_rank [Fintype d] [Fintype r] (b : Matrix d r ℝ) (a : Matrix r d ℝ) :
    (b*a).rank ≤ Fintype.card r :=
  (Matrix.rank_mul_le_left b a).trans (Matrix.rank_le_card_width b)

/-- A zero output factor leaves the pretrained residual unchanged. -/
theorem initial_write_zero [Fintype r] (a : Matrix r d ℝ) :
    (0 : Matrix d r ℝ)*a = 0 := Matrix.zero_mul a

/-- An invertible latent-coordinate change leaves the output map fixed. -/
theorem factor_gauge [Fintype r] [DecidableEq r] (b : Matrix d r ℝ) (a : Matrix r d ℝ) (g h : Matrix r r ℝ)
    (inverse : g*h=1) : (b*g)*(h*a)=b*a := by
  calc
    (b*g)*(h*a) = (b*(g*h))*a := by simp only [Matrix.mul_assoc]
    _ = b*a := by rw [inverse, Matrix.mul_one]

/-- Compute the full effective Frobenius inner product with only a
    small trace in the intermediate adapter coordinate space. -/
theorem effective_trace [Fintype d] [Fintype r] (b y : Matrix d r ℝ) (a x : Matrix r d ℝ) :
    (((b*a).transpose)*(y*x)).trace =
      ((b.transpose*y)*(x*a.transpose)).trace := by
  rw [Matrix.transpose_mul]
  calc
    ((a.transpose*b.transpose)*(y*x)).trace =
        (a.transpose*((b.transpose*y)*x)).trace := by simp only [Matrix.mul_assoc]
    _ = (((b.transpose*y)*x)*a.transpose).trace := Matrix.trace_mul_comm _ _
    _ = ((b.transpose*y)*(x*a.transpose)).trace := by rw [Matrix.mul_assoc]

#print axioms effective_rank
#print axioms initial_write_zero
#print axioms factor_gauge
#print axioms effective_trace

end AdapterGeometry
