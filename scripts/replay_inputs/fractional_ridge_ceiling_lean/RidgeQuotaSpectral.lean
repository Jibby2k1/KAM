import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity

namespace KAM.RidgeQuotaSpectral

open Matrix
open scoped BigOperators

variable {I J : Type*}

noncomputable def normSq [Fintype I] (x : I → ℝ) : ℝ := x ⬝ᵥ x

noncomputable def quad [Fintype I] (A : Matrix I I ℝ) (x : I → ℝ) : ℝ :=
  x ⬝ᵥ (A *ᵥ x)

noncomputable def trial [Fintype I] (A : Matrix I I ℝ) (b x : I → ℝ) : ℝ :=
  2 * (b ⬝ᵥ x) - quad A x

def principal [DecidableEq I] (A : Matrix I I ℝ) (s : Finset I) :
    Matrix s s ℝ := A.submatrix Subtype.val Subtype.val

def extendByZero [DecidableEq I] (s : Finset I) (x : s → ℝ) (i : I) : ℝ :=
  if hi : i ∈ s then x ⟨i, hi⟩ else 0

private theorem sum_extendByZero [DecidableEq I] [Fintype I] (s : Finset I)
    (a : I → ℝ) (x : s → ℝ) :
    (∑ i, a i * extendByZero s x i) = ∑ i : s, a i * x i := by
  calc
    _ = ∑ i ∈ s, a i * extendByZero s x i := by
      symm
      apply Finset.sum_subset (Finset.subset_univ _)
      intro i _ hi
      simp [extendByZero, hi]
    _ = _ := by
      calc
        _ = ∑ i : s, a i * extendByZero s x i :=
          @Finset.sum_subtype I ℝ _ (fun i => i ∈ s) inferInstance s (fun _ => Iff.rfl) _
        _ = _ := by simp [extendByZero]

theorem principal_preserves_norm [DecidableEq I] [Fintype I] (s : Finset I) (x : s → ℝ) :
    normSq (extendByZero s x) = normSq x := by
  unfold normSq dotProduct
  simpa only [extendByZero, Finset.coe_mem, dif_pos] using
    sum_extendByZero s (extendByZero s x) x

private theorem principal_mulVec [DecidableEq I] [Fintype I] (A : Matrix I I ℝ)
    (s : Finset I) (x : s → ℝ) (i : s) :
    (A *ᵥ extendByZero s x) i = (principal A s *ᵥ x) i := by
  change (∑ j, A i j * extendByZero s x j) = ∑ j : s, A i j * x j
  exact sum_extendByZero s (A i) x

theorem principal_preserves_quad [DecidableEq I] [Fintype I]
    (A : Matrix I I ℝ) (s : Finset I) (x : s → ℝ) :
    quad A (extendByZero s x) = quad (principal A s) x := by
  unfold quad
  rw [dotProduct_comm (extendByZero s x)]
  unfold dotProduct
  rw [sum_extendByZero]
  exact Finset.sum_congr rfl (fun i _ => by rw [principal_mulVec, mul_comm])

theorem principal_inherits_bounds [DecidableEq I] [Fintype I] (A : Matrix I I ℝ)
    (s : Finset I) (ell high : ℝ)
    (h : ∀ x, ell * normSq x ≤ quad A x ∧ quad A x ≤ high * normSq x) :
    ∀ x, ell * normSq x ≤ quad (principal A s) x ∧ quad (principal A s) x ≤ high * normSq x := by
  intro x
  simpa only [principal_preserves_quad, principal_preserves_norm] using h (extendByZero s x)

noncomputable def shift [DecidableEq I] (A : Matrix I I ℝ) (lam : ℝ) : Matrix I I ℝ :=
  A + lam • (1 : Matrix I I ℝ)

theorem shifted_quad [Fintype I] [DecidableEq I] (A : Matrix I I ℝ) (lam : ℝ) (x : I → ℝ) :
    quad (shift A lam) x = quad A x + lam * normSq x := by
  simp only [quad, shift, add_mulVec, smul_mulVec, one_mulVec, dotProduct_add,
    dotProduct_smul, smul_eq_mul, normSq]

private theorem symmetry_pairing [Fintype I] {A : Matrix I I ℝ} (hA : A.IsSymm)
    (x y : I → ℝ) : x ⬝ᵥ (A *ᵥ y) = y ⬝ᵥ (A *ᵥ x) := by
  conv_lhs => rw [dotProduct_mulVec, ← hA.eq, vecMul_transpose, dotProduct_comm]

theorem variational_square [Fintype I] {A : Matrix I I ℝ} {b z : I → ℝ}
    (hA : A.IsSymm) (hs : A *ᵥ z = b) (x : I → ℝ) :
    trial A b x = b ⬝ᵥ z - quad A (x - z) := by
  have hp := symmetry_pairing hA z x
  rw [hs] at hp
  unfold trial quad
  rw [mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, hs, hp, dotProduct_comm x b,
    dotProduct_comm z b]
  ring

private theorem normSq_nonnegative [Fintype I] (x : I → ℝ) : 0 ≤ normSq x :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

private theorem injective_of_positive_lower [Fintype I]
    {A : Matrix I I ℝ} {lo : ℝ} (hlo : 0 < lo)
    (h : ∀ z, lo * normSq z ≤ quad A z) : Function.Injective A.mulVec := by
  intro x y eq
  have hz : A *ᵥ (x - y) = 0 := by rw [mulVec_sub, eq, sub_self]
  have he := h (x - y)
  rw [quad, hz, dotProduct_zero] at he
  have hn : normSq (x - y) = 0 := by
    have hnon := normSq_nonnegative (x - y)
    nlinarith
  exact sub_eq_zero.mp (dotProduct_self_eq_zero.mp hn)

private theorem solve_of_positive_lower [Fintype I] [DecidableEq I]
    {A : Matrix I I ℝ} {lo : ℝ} (hlo : 0 < lo)
    (h : ∀ z, lo * normSq z ≤ quad A z) (b : I → ℝ) :
    A *ᵥ (A⁻¹ *ᵥ b) = b := by
  have hinj := injective_of_positive_lower hlo h
  have hdet := (Matrix.isUnit_iff_isUnit_det A).mp (Matrix.mulVec_injective_iff_isUnit.mp hinj)
  rw [mulVec_mulVec, mul_nonsing_inv _ hdet, one_mulVec]

theorem inverse_quadratic_sandwich [Fintype I] [DecidableEq I] {A : Matrix I I ℝ}
    (hA : A.IsSymm) (lo hi : ℝ) (hlo : 0 < lo) (hhi : 0 < hi)
    (h : ∀ x, lo * normSq x ≤ quad A x ∧ quad A x ≤ hi * normSq x)
    (b : I → ℝ) :
    normSq b / hi ≤ quad A⁻¹ b ∧ quad A⁻¹ b ≤ normSq b / lo := by
  let z := A⁻¹ *ᵥ b
  have hs : A *ᵥ z = b := solve_of_positive_lower hlo (fun x => (h x).1) b
  have hloTrial : trial A b (hi⁻¹ • b) ≤ b ⬝ᵥ z := by
    rw [variational_square hA hs]
    have hp := (h (hi⁻¹ • b - z)).1
    linarith [mul_nonneg hlo.le (normSq_nonnegative (hi⁻¹ • b - z))]
  have lower : normSq b / hi ≤ trial A b (hi⁻¹ • b) := by
    have hq := (h (hi⁻¹ • b)).2
    unfold trial
    calc
      _ = 2 * (b ⬝ᵥ (hi⁻¹ • b)) - hi * normSq (hi⁻¹ • b) := by
        simp only [normSq, smul_dotProduct, dotProduct_smul, smul_eq_mul]
        field_simp
        ring
      _ ≤ _ := by linarith
  have hoptim : trial A b z = b ⬝ᵥ z := by
    rw [variational_square hA hs, sub_self]
    simp [quad]
  have upper : trial A b z ≤ normSq b / lo := by
    have he : 0 ≤ lo * normSq (z - lo⁻¹ • b) := mul_nonneg hlo.le (normSq_nonnegative _)
    have hq := (h z).1
    unfold trial
    calc
      _ ≤ 2 * (b ⬝ᵥ z) - lo * normSq z := by linarith
      _ = normSq b / lo - lo * normSq (z - lo⁻¹ • b) := by
        simp only [normSq, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul,
          smul_eq_mul, dotProduct_comm z b]
        field_simp
        ring
      _ ≤ _ := by linarith
  refine ⟨lower.trans hloTrial, ?_⟩
  change b ⬝ᵥ z ≤ normSq b / lo
  rwa [← hoptim]

noncomputable def columnEnergy [Fintype J] (B : Matrix J I ℝ) (i : I) : ℝ :=
  ∑ j, B j i ^ 2

noncomputable def selectedGain [Fintype J] [DecidableEq I]
    (K : Matrix I I ℝ) (B : Matrix J I ℝ) (s : Finset I) (lam : ℝ) : ℝ :=
  let Bsel := B.submatrix id (Subtype.val : s → I)
  (Bsel * (shift (principal K s) lam)⁻¹ * Bselᵀ).trace

theorem trace_as_row_sum [Fintype I] [Fintype J] (A : Matrix I I ℝ) (B : Matrix J I ℝ) :
    (B * A * Bᵀ).trace = ∑ j, quad A (B j) := by
  rw [Matrix.mul_assoc]
  unfold Matrix.trace quad
  apply Finset.sum_congr rfl
  intro j _
  simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.mulVec, dotProduct]

private theorem row_norm_sum_eq_column_energy [Fintype J] [DecidableEq I]
    (B : Matrix J I ℝ) (s : Finset I) :
    (∑ j, normSq (fun i : s => B j i)) = ∑ i ∈ s, columnEnergy B i := by
  simp only [normSq, dotProduct, ← pow_two]
  rw [Finset.sum_comm]
  exact (@Finset.sum_subtype I ℝ _ (fun i => i ∈ s) inferInstance s (fun _ => Iff.rfl)
    (columnEnergy B)).symm

theorem selected_trace_sandwich [Fintype I] [Fintype J] [DecidableEq I]
    (K : Matrix I I ℝ) (B : Matrix J I ℝ) (s : Finset I) (lam ell high : ℝ)
    (symm : K.IsSymm) (hlo : 0 < lam + ell) (hhi : 0 < lam + high)
    (bounds : ∀ x, ell * normSq x ≤ quad K x ∧ quad K x ≤ high * normSq x) :
    (∑ i ∈ s, columnEnergy B i) / (lam + high) ≤ selectedGain K B s lam ∧
      selectedGain K B s lam ≤ (∑ i ∈ s, columnEnergy B i) / (lam + ell) := by
  let A := shift (principal K s) lam
  have hs : A.IsSymm := (symm.submatrix _).add (Matrix.isSymm_one.smul _)
  have h : ∀ x : s → ℝ, (lam + ell) * normSq x ≤ quad A x ∧
      quad A x ≤ (lam + high) * normSq x := by
    intro x
    have hx := principal_inherits_bounds K s ell high bounds x
    change _ ≤ quad (shift (principal K s) lam) x ∧
      quad (shift (principal K s) lam) x ≤ _
    rw [shifted_quad]
    constructor <;> linarith [hx.1, hx.2]
  have hg (j : J) := inverse_quadratic_sandwich hs _ _ hlo hhi h (fun i => B j i)
  unfold selectedGain
  rw [trace_as_row_sum, ← row_norm_sum_eq_column_energy B s, Finset.sum_div, Finset.sum_div]
  exact ⟨Finset.sum_le_sum (fun j _ => (hg j).1), Finset.sum_le_sum (fun j _ => (hg j).2)⟩

theorem trace_gain_le_full_pool [Fintype I] [Fintype J] [DecidableEq I]
    (K : Matrix I I ℝ) (B : Matrix J I ℝ) (s : Finset I) (lam ell : ℝ)
    (symm : K.IsSymm) (hlo : 0 < lam + ell)
    (bounds : ∀ x, ell * normSq x ≤ quad K x) :
    selectedGain K B s lam ≤ (B * (shift K lam)⁻¹ * Bᵀ).trace := by
  let A := shift K lam
  let C := shift (principal K s) lam
  have hA : A.IsSymm := symm.add (Matrix.isSymm_one.smul _)
  have hC : C.IsSymm := (symm.submatrix _).add (Matrix.isSymm_one.smul _)
  have hfull (x : I → ℝ) : (lam + ell) * normSq x ≤ quad A x := by
    change _ ≤ quad (shift K lam) x
    rw [shifted_quad]
    linarith [bounds x]
  have hp (x : s → ℝ) : quad A (extendByZero s x) = quad C x := by
    unfold A C
    rw [shifted_quad, shifted_quad, principal_preserves_quad, principal_preserves_norm]
  have hsub (x : s → ℝ) : (lam + ell) * normSq x ≤ quad C x := by
    simpa only [hp, principal_preserves_norm] using hfull (extendByZero s x)
  unfold selectedGain
  rw [trace_as_row_sum, trace_as_row_sum]
  apply Finset.sum_le_sum
  intro j _
  let b : I → ℝ := B j
  let d : s → ℝ := fun i => b i
  let y := A⁻¹ *ᵥ b
  let z := C⁻¹ *ᵥ d
  have hy : A *ᵥ y = b := solve_of_positive_lower hlo hfull b
  have hz : C *ᵥ z = d := solve_of_positive_lower hlo hsub d
  have hb : b ⬝ᵥ extendByZero s z = d ⬝ᵥ z := sum_extendByZero s b z
  change d ⬝ᵥ z ≤ b ⬝ᵥ y
  calc
    _ = trial C d z := by rw [variational_square hC hz, sub_self]; simp [quad]
    _ = trial A b (extendByZero s z) := by rw [trial, trial, hb, hp]
    _ ≤ _ := by
      rw [variational_square hA hy]
      have h := hfull (extendByZero s z - y)
      linarith [mul_nonneg hlo.le (normSq_nonnegative (extendByZero s z - y))]

theorem constant_diagonal_exact [Fintype I] [DecidableEq I] (p : ℝ)
    (hp : 0 < p) (b : I → ℝ) :
    quad ((p • (1 : Matrix I I ℝ))⁻¹) b = normSq b / p := by
  have hs : (p • (1 : Matrix I I ℝ)).IsSymm := Matrix.isSymm_one.smul _
  have hh (x : I → ℝ) : quad (p • (1 : Matrix I I ℝ)) x = p * normSq x := by
    simp only [quad, smul_mulVec, one_mulVec, normSq, dotProduct_smul, smul_eq_mul]
  exact le_antisymm
    (inverse_quadratic_sandwich hs p p hp hp (fun x => by simp only [hh, le_refl, and_self]) b).2
    (inverse_quadratic_sandwich hs p p hp hp (fun x => by simp only [hh, le_refl, and_self]) b).1

def identicalGram : Matrix I I ℝ := Matrix.of (fun _ _ => 1)

theorem identical_gram_inverse_exact [Fintype I] [DecidableEq I] (lam b : ℝ)
    (hlam : 0 < lam) :
    quad (shift (identicalGram (I := I)) lam)⁻¹ (fun _ => b) =
      (Fintype.card I : ℝ) * b ^ 2 / (lam + (Fintype.card I : ℝ)) := by
  let K : Matrix I I ℝ := identicalGram
  let A := shift K lam
  let n : ℝ := Fintype.card I
  let v : I → ℝ := fun _ => b / (lam + n)
  have hmul (x : I → ℝ) (i : I) : (K *ᵥ x) i = ∑ j, x j := by
    simp [K, identicalGram, Matrix.mulVec, dotProduct]
  have hq (x : I → ℝ) : quad K x = (∑ j, x j) ^ 2 := by
    simp only [quad, dotProduct, hmul, ← Finset.sum_mul, pow_two]
  have hlower (x : I → ℝ) : lam * normSq x ≤ quad A x := by
    change _ ≤ quad (shift K lam) x
    rw [shifted_quad, hq]
    exact le_add_of_nonneg_left (sq_nonneg _)
  have hden : 0 < lam + n := add_pos_of_pos_of_nonneg hlam (Nat.cast_nonneg _)
  have hv : A *ᵥ v = fun _ => b := by
    funext i
    change (shift K lam *ᵥ v) i = b
    simp only [shift, add_mulVec, smul_mulVec, one_mulVec, Pi.add_apply, Pi.smul_apply,
      smul_eq_mul, hmul, v, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    change n * (b / (lam + n)) + lam * (b / (lam + n)) = b
    field_simp
    ring
  have hy := solve_of_positive_lower hlam hlower (fun _ => b)
  have hval : A⁻¹ *ᵥ (fun _ => b) = v :=
    injective_of_positive_lower hlam hlower (hy.trans hv.symm)
  change (fun _ : I => b) ⬝ᵥ (A⁻¹ *ᵥ (fun _ => b)) = n * b ^ 2 / (lam + n)
  rw [hval]
  simp only [dotProduct, v, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  change n * (b * (b / (lam + n))) = n * b ^ 2 / (lam + n)
  ring

end KAM.RidgeQuotaSpectral
