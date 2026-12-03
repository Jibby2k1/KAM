import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Spectrum
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

open scoped BigOperators Matrix
open Finset Matrix

namespace KAM.SecondMomentTransfer

variable {n m α β : Type*} [Fintype n] [Fintype m] [Fintype α] [Fintype β]

/-- The raw weighted second moment in the same coordinates as the score operator. -/
noncomputable def secondMoment (w : α → ℝ) (x : α → n → ℝ) : Matrix n n ℝ :=
  Matrix.of fun i j => ∑ k, w k * x k i * x k j

/-- The gain of a single query feature under a fixed design contrast. -/
noncomputable def gain (D : Matrix n n ℝ) (x : n → ℝ) : ℝ :=
  ∑ i, ∑ j, x i * D i j * x j

noncomputable def meanGain (D : Matrix n n ℝ) (w : α → ℝ) (x : α → n → ℝ) : ℝ :=
  ∑ k, w k * gain D (x k)

noncomputable def energy (w : α → ℝ) (x : α → n → ℝ) : ℝ :=
  ∑ k, w k * (∑ i, x k i ^ 2)

omit [Fintype m] [Fintype β] in
/-- A whole finite population of quadratic gains factors through a single moment. -/
theorem mean_gain_trace (D : Matrix n n ℝ) (w : α → ℝ) (x : α → n → ℝ) :
    meanGain D w x = trace (D * secondMoment w x) := by
  unfold meanGain gain secondMoment trace
  simp only [Matrix.diag, Matrix.mul_apply, Matrix.of_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  exact Finset.sum_congr rfl fun k _ => by ring

omit [Fintype m] in
/-- Two rosters may have different cardinality and normalized weights. -/
theorem gap_trace (D : Matrix n n ℝ) (w : α → ℝ) (v : β → ℝ)
    (x : α → n → ℝ) (y : β → n → ℝ) :
    meanGain D w x - meanGain D v y = trace (D * (secondMoment w x - secondMoment v y)) := by
  rw [mean_gain_trace, mean_gain_trace, mul_sub, trace_sub]

omit [Fintype m] [Fintype β] in
/-- The trace of the moment is measured mean squared feature norm. -/
theorem trace_moment_energy (w : α → ℝ) (x : α → n → ℝ) :
    trace (secondMoment w x) = energy w x := by
  unfold trace secondMoment energy
  simp only [Matrix.diag, Matrix.of_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => ?_
  ring

omit [Fintype n] [Fintype m] [Fintype β] in
/-- Real weighted moments are symmetric, even when the weights are not a probability law. -/
theorem moment_isHermitian (w : α → ℝ) (x : α → n → ℝ) : (secondMoment w x).IsHermitian := by
  unfold Matrix.IsHermitian
  rw [Matrix.conjTranspose_eq_transpose_of_trivial]
  ext i j
  simp only [Matrix.transpose_apply, secondMoment, Matrix.of_apply]
  exact Finset.sum_congr rfl fun k _ => by ring

omit [Fintype m] [Fintype β] in
/-- Unit features and weights summing to one give exact unit mean energy. -/
theorem unit_normalizes_energy (w : α → ℝ) (x : α → n → ℝ)
    (hunit : ∀ k, ∑ i, x k i ^ 2 = 1) (hweights : ∑ k, w k = 1) : energy w x = 1 := by
  simpa [energy, hunit] using hweights

omit [Fintype m] in
/-- Identical uncentered moments imply identical mean gains for every fixed contrast. -/
theorem equal_moments_cancel (D : Matrix n n ℝ) (w : α → ℝ) (v : β → ℝ)
    (x : α → n → ℝ) (y : β → n → ℝ) (h : secondMoment w x = secondMoment v y) :
    meanGain D w x = meanGain D v y := by
  rw [mean_gain_trace, mean_gain_trace, h]

omit [Fintype α] [Fintype β] in
/-- Rectangular columns are sufficient. The same identity handles spectral modes and low-rank factors. -/
theorem signed_factor_pairing [DecidableEq m] (D : Matrix n n ℝ) (U : Matrix n m ℝ)
    (eig : m → ℝ) :
    trace (D * (U * diagonal eig * Uᵀ)) = ∑ i, eig i * (Uᵀ * D * U) i i := by
  rw [trace_mul_cycle', ← Matrix.mul_assoc, Matrix.mul_assoc Uᵀ D U, ← Matrix.mul_assoc]
  simp only [trace, Matrix.diag, Matrix.mul_diagonal, mul_comm, ← Matrix.mul_assoc]

omit [Fintype α] [Fintype β] in
/-- A rectangular signed-factor certificate bounds the ambient operator rank. -/
theorem signed_factor_rank [DecidableEq m] (U : Matrix n m ℝ) (eig : m → ℝ) :
    (U * diagonal eig * Uᵀ).rank ≤ Fintype.card m :=
  (Matrix.rank_mul_le_left _ _).trans <|
    (Matrix.rank_mul_le_left _ _).trans <| Matrix.rank_le_card_width U

omit [Fintype α] [Fintype β] in
/-- The trace of a signed moment square can be computed solely from the compact Gram. -/
theorem signed_gram_trace_square [DecidableEq m] (U : Matrix n m ℝ) (eig : m → ℝ) :
    let Δ := U * diagonal eig * Uᵀ
    let G := Uᵀ * U
    trace (Δ * Δ) = ∑ i, ∑ j, eig i * eig j * G i j ^ 2 := by
  dsimp only
  let G := Uᵀ * U
  let E := diagonal eig
  have hG (i j) : G i j = G j i := by
    simp only [G, Matrix.mul_apply, transpose_apply, mul_comm]
  change trace ((U * E * Uᵀ) * (U * E * Uᵀ)) = ∑ i, ∑ j, eig i * eig j * G i j ^ 2
  calc
    trace ((U * E * Uᵀ) * (U * E * Uᵀ)) = trace ((U * E * G * E) * Uᵀ) := by
      simp only [G, Matrix.mul_assoc]
    _ = trace ((G * E) * (G * E)) := by
      rw [trace_mul_comm]
      simp only [G, Matrix.mul_assoc]
    _ = _ := by
      have hE (i j) : (G * E) i j = G i j * eig j := Matrix.mul_diagonal _ _ _ _
      unfold trace
      simp only [Matrix.diag]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Matrix.mul_apply]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hE, hE, hG j i]
      ring

omit [Fintype α] [Fintype β] in
/-- The triangle bound uses only individual projected second-energy shifts in the signed factors. -/
theorem signed_factor_bound [DecidableEq m] (Δ : Matrix n n ℝ) (U : Matrix n m ℝ)
    (eig : m → ℝ) :
    |trace ((U * diagonal eig * Uᵀ) * Δ)| ≤ ∑ i, |eig i * (Uᵀ * Δ * U) i i| := by
  rw [trace_mul_comm, signed_factor_pairing]
  exact Finset.abs_sum_le_sum_abs ..

omit [Fintype α] [Fintype β] in
/-- Equal projected second energies on nonzero design modes alone suffice. -/
theorem design_mode_cancellation [DecidableEq m] (U : Matrix n m ℝ) (eig : m → ℝ)
    (C₁ C₂ : Matrix n n ℝ)
    (h : ∀ i, eig i ≠ 0 → (Uᵀ * C₁ * U) i i = (Uᵀ * C₂ * U) i i) :
    trace ((U * diagonal eig * Uᵀ) * (C₁ - C₂)) = 0 := by
  rw [trace_mul_comm, signed_factor_pairing]
  refine Finset.sum_eq_zero fun i _ => ?_
  by_cases hz : eig i = 0
  · simp [hz]
  · rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.sub_apply, h i hz, sub_self, mul_zero]

omit [Fintype m] [Fintype α] [Fintype β] in
/-- An actual real symmetric moment shift has the signed orthogonal spectral formula. -/
theorem spectral_moment_pairing [DecidableEq n] (D Δ : Matrix n n ℝ) (h : Δ.IsHermitian) :
    let U := (h.eigenvectorUnitary : Matrix n n ℝ)
    trace (D * Δ) = ∑ i, h.eigenvalues i * (Uᵀ * D * U) i i := by
  dsimp only
  have hd := h.spectral_theorem
  rw [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] at hd
  change Δ = (h.eigenvectorUnitary : Matrix n n ℝ) * diagonal h.eigenvalues *
    (h.eigenvectorUnitary : Matrix n n ℝ)ᵀ at hd
  exact (congrArg (fun M => trace (D * M)) hd).trans (signed_factor_pairing D _ _)

section Envelope

variable {ι : Type*} [Fintype ι]

noncomputable def upperMode (eig a b : ℝ) : ℝ := eig * (if 0 ≤ eig then b else a)
noncomputable def lowerMode (eig a b : ℝ) : ℝ := eig * (if 0 ≤ eig then a else b)

/-- A trace-square certificate bounds the squared nuclear term in compact spectral support. -/
theorem spectral_mass_sq_bound (eig : ι → ℝ) :
    (∑ i, |eig i|) ^ 2 ≤ (Fintype.card ι : ℝ) * ∑ i, eig i ^ 2 := by
  simpa [sq_abs] using
    (Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset ι) (fun _ => (1 : ℝ)) (fun i => |eig i|))

/-- Exact sharp extrema over the whole interval of each diagonal design energy. -/
theorem scalar_signed_envelope (eig d : ι → ℝ) (a b : ℝ)
    (lo : ∀ i, a ≤ d i) (hi : ∀ i, d i ≤ b) :
    (∑ i, lowerMode (eig i) a b) ≤ (∑ i, eig i * d i) ∧
      (∑ i, eig i * d i) ≤ ∑ i, upperMode (eig i) a b := by
  constructor
  · apply Finset.sum_le_sum
    intro i _
    by_cases h : 0 ≤ eig i
    · simpa [lowerMode, h] using mul_le_mul_of_nonneg_left (lo i) h
    · simpa [lowerMode, h] using mul_le_mul_of_nonpos_left (hi i) (le_of_lt (lt_of_not_ge h))
  · apply Finset.sum_le_sum
    intro i _
    by_cases h : 0 ≤ eig i
    · simpa [upperMode, h] using mul_le_mul_of_nonneg_left (hi i) h
    · simpa [upperMode, h] using mul_le_mul_of_nonpos_left (lo i) (le_of_lt (lt_of_not_ge h))

/-- The endpoints are attained by matching the orthogonal spectral sign. -/
theorem scalar_envelope_attained (eig : ι → ℝ) (a b : ℝ) (h : a ≤ b) :
    ∃ dlo dhi : ι → ℝ, (∀ i, dlo i ∈ Set.Icc a b) ∧ (∀ i, dhi i ∈ Set.Icc a b) ∧
      (∑ i, eig i * dlo i) = (∑ i, lowerMode (eig i) a b) ∧
      (∑ i, eig i * dhi i) = ∑ i, upperMode (eig i) a b := by
  refine ⟨fun i => if 0 ≤ eig i then a else b, fun i => if 0 ≤ eig i then b else a, ?_, ?_, rfl, rfl⟩
  · intro i
    by_cases hi : 0 ≤ eig i <;> simp [hi, h]
  · intro i
    by_cases hi : 0 ≤ eig i <;> simp [hi, h]

/-- Center the spectral enclosure. The trace term is explicit when mean feature energy differs. -/
theorem centered_signed_bound (eig d : ι → ℝ) (a b : ℝ)
    (lo : ∀ i, a ≤ d i) (hi : ∀ i, d i ≤ b) :
    |(∑ i, eig i * d i) - (a + b) / 2 * (∑ i, eig i)| ≤ (b - a) / 2 * (∑ i, |eig i|) := by
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  calc
    |∑ i, (eig i * d i - (a + b) / 2 * eig i)|
      ≤ ∑ i, |eig i * d i - (a + b) / 2 * eig i| := Finset.abs_sum_le_sum_abs ..
    _ ≤ (b - a) / 2 * (∑ i, |eig i|) := by
      rw [Finset.mul_sum]
      apply Finset.sum_le_sum
      intro i _
      rw [show eig i * d i - (a + b) / 2 * eig i = eig i * (d i - (a + b) / 2) by ring, abs_mul]
      have hr : |d i - (a + b) / 2| ≤ (b - a) / 2 := by
        rw [abs_le]
        constructor <;> linarith [lo i, hi i]
      simpa [mul_comm] using (mul_le_mul_of_nonneg_left hr (abs_nonneg (eig i)))

/-- For equal mean energies, only the signed spread of the moment spectrum remains. -/
theorem trace_zero_nuclear_bound (eig d : ι → ℝ) (a b : ℝ)
    (lo : ∀ i, a ≤ d i) (hi : ∀ i, d i ≤ b) (hz : ∑ i, eig i = 0) :
    |∑ i, eig i * d i| ≤ (b - a) / 2 * (∑ i, |eig i|) := by
  simpa [hz] using centered_signed_bound eig d a b lo hi

end Envelope

omit [Fintype α] [Fintype β] in
/-- The sign extremizers are valid matrix contrasts on the orthogonal support. -/
theorem diagonal_design_realizes [DecidableEq m] (U : Matrix n m ℝ) (d : m → ℝ)
    (hU : Uᵀ * U = 1) : Uᵀ * (U * diagonal d * Uᵀ) * U = diagonal d := by
  calc
    Uᵀ * (U * diagonal d * Uᵀ) * U = (Uᵀ * U) * diagonal d * (Uᵀ * U) := by
      simp only [Matrix.mul_assoc]
    _ = diagonal d := by simp [hU]

omit [Fintype m] [Fintype α] [Fintype β] in
/-- Ordinary real eigenvalues sum to the signed mean-energy shift. -/
theorem eigenvalue_sum_eq_trace [DecidableEq n] (Δ : Matrix n n ℝ) (h : Δ.IsHermitian) :
    (∑ i, h.eigenvalues i) = trace Δ := by
  let U := (h.eigenvectorUnitary : Matrix n n ℝ)
  have hU : Uᵀ * U = 1 := by
    simpa only [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using
      (unitary.coe_star_mul_self h.eigenvectorUnitary)
  have hf := spectral_moment_pairing (1 : Matrix n n ℝ) Δ h
  change trace (1 * Δ) = ∑ i, h.eigenvalues i * (Uᵀ * (1 : Matrix n n ℝ) * U) i i at hf
  simpa [hU] using hf.symm

omit [Fintype m] [Fintype α] [Fintype β] in
/-- The squared moment trace is the sum of squared real eigenvalues. -/
theorem trace_square_eq_spectral_energy [DecidableEq n] (Δ : Matrix n n ℝ) (h : Δ.IsHermitian) :
    trace (Δ * Δ) = ∑ i, h.eigenvalues i ^ 2 := by
  let U := (h.eigenvectorUnitary : Matrix n n ℝ)
  have hd := h.spectral_theorem
  rw [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] at hd
  change Δ = U * diagonal h.eigenvalues * Uᵀ at hd
  have hU : Uᵀ * U = 1 := by
    simpa only [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using
      (unitary.coe_star_mul_self h.eigenvectorUnitary)
  calc
    trace (Δ * Δ) = trace ((U * diagonal h.eigenvalues * Uᵀ) * (U * diagonal h.eigenvalues * Uᵀ)) :=
      (congrArg (fun M => trace (M * M)) hd)
    _ = _ := by
      rw [signed_gram_trace_square, hU]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [Matrix.one_apply]
      calc
        (∑ j, h.eigenvalues i * h.eigenvalues j * (if i = j then 1 else 0) ^ 2)
            = ∑ j, if i = j then h.eigenvalues i ^ 2 else 0 := by
          refine Finset.sum_congr rfl fun j _ => ?_
          by_cases h : i = j
          · subst j
            simp [pow_two]
          · simp [h]
        _ = h.eigenvalues i ^ 2 := by simp

omit [Fintype m] [Fintype α] [Fintype β] in
/-- The interval for the fixed design energy produces a centered spectral bound. -/
theorem centered_matrix_bound [DecidableEq n] (D Δ : Matrix n n ℝ) (h : Δ.IsHermitian)
    (a b : ℝ)
    (lo : ∀ i, a ≤ ((h.eigenvectorUnitary : Matrix n n ℝ)ᵀ * D * h.eigenvectorUnitary.val) i i)
    (hi : ∀ i, ((h.eigenvectorUnitary : Matrix n n ℝ)ᵀ * D * h.eigenvectorUnitary.val) i i ≤ b) :
    |trace (D * Δ) - (a + b) / 2 * trace Δ| ≤ (b - a) / 2 * ∑ i, |h.eigenvalues i| := by
  rw [← eigenvalue_sum_eq_trace Δ h, spectral_moment_pairing D Δ h]
  exact centered_signed_bound _ _ a b lo hi

omit [Fintype m] in
/-- The trace term vanishes for equal weighted mean feature energy, including weighted unit rosters. -/
theorem equal_energy_moment_bound [DecidableEq n] (D : Matrix n n ℝ) (w : α → ℝ) (v : β → ℝ)
    (x : α → n → ℝ) (y : β → n → ℝ) (a b : ℝ)
    (h : (secondMoment w x - secondMoment v y).IsHermitian)
    (lo : ∀ i, a ≤ ((h.eigenvectorUnitary : Matrix n n ℝ)ᵀ * D * h.eigenvectorUnitary.val) i i)
    (hi : ∀ i, ((h.eigenvectorUnitary : Matrix n n ℝ)ᵀ * D * h.eigenvectorUnitary.val) i i ≤ b)
    (henergy : energy w x = energy v y) :
    |meanGain D w x - meanGain D v y| ≤ (b - a) / 2 * ∑ i, |h.eigenvalues i| := by
  rw [gap_trace]
  have hz : trace (secondMoment w x - secondMoment v y) = 0 := by
    rw [trace_sub, trace_moment_energy, trace_moment_energy, henergy, sub_self]
  simpa [hz] using centered_matrix_bound D _ h a b lo hi

end KAM.SecondMomentTransfer
