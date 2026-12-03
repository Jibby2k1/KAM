import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Tactic.Ring

namespace KAM.FitJointNull

open Matrix Module
open scoped BigOperators Matrix

noncomputable def scoreLinear {p d : ℕ} (q : Fin p → ℝ) (k : Fin d → ℝ) :
    Matrix (Fin p) (Fin d) ℝ →ₗ[ℝ] ℝ :=
  (dotProductBilin ℝ ℝ k).comp (Matrix.vecMulBilin ℝ ℝ q)

theorem score_apply {p d : ℕ} (q : Fin p → ℝ) (k : Fin d → ℝ)
    (W : Matrix (Fin p) (Fin d) ℝ) :
    scoreLinear q k W = (q ᵥ* W) ⬝ᵥ k := by
  show k ⬝ᵥ (q ᵥ* W) = (q ᵥ* W) ⬝ᵥ k
  exact dotProduct_comm _ _

theorem score_lift {p r d : ℕ} (q : Fin p → ℝ) (k : Fin d → ℝ)
    (L : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin d) ℝ) :
    scoreLinear q k (L*A) = scoreLinear (q ᵥ* L) k A := by
  rw [score_apply, score_apply, Matrix.vecMul_vecMul]

theorem score_key_contrast {p d : ℕ} (q : Fin p → ℝ) (a b : Fin d → ℝ)
    (W : Matrix (Fin p) (Fin d) ℝ) :
    scoreLinear q (a-b) W = scoreLinear q a W - scoreLinear q b W := by
  simp only [score_apply, dotProduct_sub]

theorem lift_injective {p r d : ℕ} (L : Matrix (Fin p) (Fin r) ℝ)
    (hinj : Function.Injective L.mulVec) :
    Function.Injective (fun A : Matrix (Fin r) (Fin d) ℝ => L*A) := by
  intro A B h
  ext i j
  have hcol : L *ᵥ (fun z => A z j) = L *ᵥ (fun z => B z j) :=
    funext fun z => congrFun (congrFun h z) j
  exact congrFun (hinj hcol) i

theorem lift_rank_le {p r d : ℕ} (L : Matrix (Fin p) (Fin r) ℝ)
    (A : Matrix (Fin r) (Fin d) ℝ) : (L*A).rank ≤ r :=
  (Matrix.rank_mul_le_left L A).trans (Matrix.rank_le_width L)

section Equations

variable {E : Type*} [Fintype E] {r d : ℕ}

noncomputable def anchored (a : E → ℕ) (q : E → Fin r → ℝ)
    (k : (e : E) → Option (Fin (a e)) → Fin d → ℝ) :
    Matrix (Fin r) (Fin d) ℝ →ₗ[ℝ] ((Σ e, Fin (a e)) → ℝ) :=
  LinearMap.pi fun u => scoreLinear (q u.1) (k u.1 (some u.2)) - scoreLinear (q u.1) (k u.1 none)

theorem anchored_kernel_dimension (a : E → ℕ) (q : E → Fin r → ℝ)
    (k : (e : E) → Option (Fin (a e)) → Fin d → ℝ) :
    r*d - (∑ e, a e) ≤ finrank ℝ (LinearMap.ker (anchored a q k)) := by
  let f := anchored a q k
  have h := f.finrank_range_add_finrank_ker
  have hR := (LinearMap.range f).finrank_le
  have heq : finrank ℝ ((Σ e, Fin (a e)) → ℝ) = ∑ e, a e := by
    simp [Module.finrank_fintype_fun_eq_card, Fintype.card_sigma]
  have hd : finrank ℝ (Matrix (Fin r) (Fin d) ℝ) = r*d := by
    simp [Module.finrank_matrix]
  rw [heq] at hR
  rw [hd] at h
  change r*d - (∑ e, a e) ≤ finrank ℝ (LinearMap.ker f)
  omega

omit [Fintype E] in
theorem zero_anchored_iff_constant (a : E → ℕ) (q : E → Fin r → ℝ)
    (k : (e : E) → Option (Fin (a e)) → Fin d → ℝ)
    (A : Matrix (Fin r) (Fin d) ℝ) :
    anchored a q k A = 0 ↔
      ∀ e j, scoreLinear (q e) (k e j) A = scoreLinear (q e) (k e none) A := by
  constructor
  · intro h e j
    cases j with
    | none => rfl
    | some j =>
      have h0 := congrFun h ⟨e, j⟩
      exact sub_eq_zero.mp h0
  · intro h
    funext u
    exact sub_eq_zero.mpr (h u.1 (some u.2))

theorem constant_iff_pairwise_zero {K : Type*} (f : K → ℝ) (ref : K) :
    (∀ i, f i = f ref) ↔ ∀ i j, f i - f j = 0 := by
  constructor
  · intro h i j
    rw [h i, h j, sub_self]
  · intro h i
    exact sub_eq_zero.mp (h i ref)

end Equations

section Annihilation

variable {O : Type*} [Fintype O] {p r : ℕ}

omit [Fintype O] in
theorem annihilator_dimension_exact (Q : Matrix O (Fin p) ℝ) :
    finrank ℝ (LinearMap.ker Q.mulVecLin) = p - Q.rank := by
  have h := Q.mulVecLin.finrank_range_add_finrank_ker
  change Q.rank + finrank ℝ (LinearMap.ker Q.mulVecLin) = finrank ℝ (Fin p → ℝ) at h
  rw [Module.finrank_fintype_fun_eq_card, Fintype.card_fin] at h
  omega

theorem annihilator_dimension (Q : Matrix O (Fin p) ℝ) :
    p - Fintype.card O ≤ finrank ℝ (LinearMap.ker Q.mulVecLin) := by
  have hR := Q.rank_le_card_height
  rw [annihilator_dimension_exact]
  omega

theorem exists_injective_left_annihilator (Q : Matrix O (Fin p) ℝ)
    (hr : r ≤ p - Fintype.card O) :
    ∃ L : Matrix (Fin p) (Fin r) ℝ, Function.Injective L.mulVec ∧ Q*L = 0 := by
  obtain ⟨v, hv⟩ := exists_linearIndependent_of_le_finrank (R := ℝ)
    (hr.trans (annihilator_dimension Q))
  let L : Matrix (Fin p) (Fin r) ℝ := fun i j => (v j).1 i
  refine ⟨L, Matrix.mulVec_injective_iff.mpr ?_, ?_⟩
  · change LinearIndependent ℝ ((LinearMap.ker Q.mulVecLin).subtype ∘ v)
    exact hv.map' _ (LinearMap.ker_eq_bot.mpr Subtype.val_injective)
  · ext i j
    have h : Q.mulVecLin (v j).1 = 0 := (v j).2
    exact congrFun h i

omit [Fintype O] in
theorem omitted_scores_zero {d : ℕ} (Q : Matrix O (Fin p) ℝ)
    (L : Matrix (Fin p) (Fin r) ℝ) (h : Q*L = 0)
    (A : Matrix (Fin r) (Fin d) ℝ) (i : O) (k : Fin d → ℝ) :
    scoreLinear (Q i) k (L*A) = 0 := by
  have hr : Q i ᵥ* L = 0 := funext fun j => congrFun (congrFun h i) j
  rw [score_lift, hr, score_apply, Matrix.zero_vecMul, zero_dotProduct]

end Annihilation

section Product

variable {I : Type*} [Fintype I] {p d : ℕ}

noncomputable def referenceEnergy (weight : I → ℝ) (x : I → ℝ) : ℝ :=
  ∑ i, weight i * (x i)^2

theorem positive_energy_from_injective_reference
    (P : Matrix (Fin p) (Fin d) ℝ → (I → ℝ)) (hP : Function.Injective P) (h0 : P 0 = 0)
    (weight : I → ℝ) (hw : ∀ i, 0 < weight i) (W : Matrix (Fin p) (Fin d) ℝ) (hW : W ≠ 0) :
    0 < referenceEnergy weight (P W) := by
  classical
  have hterm (i : I) : 0 ≤ weight i * (P W i)^2 := mul_nonneg (hw i).le (sq_nonneg _)
  by_contra! hn
  have hsum : referenceEnergy weight (P W) = 0 :=
    le_antisymm hn (Finset.sum_nonneg fun i _ => hterm i)
  apply hW
  apply hP
  rw [h0]
  funext i
  have hzero := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hterm j)).mp hsum i (Finset.mem_univ i)
  exact pow_eq_zero ((mul_eq_zero.mp hzero).resolve_left (hw i).ne')

theorem product_grid_injective_of_left_inverses {U V : Type*} [Fintype U] [Fintype V]
    (Q : Matrix U (Fin p) ℝ) (K : Matrix V (Fin d) ℝ)
    (L : Matrix (Fin p) U ℝ) (M : Matrix (Fin d) V ℝ)
    (hQ : L*Q = 1) (hK : M*K = 1) :
    Function.Injective (fun W : Matrix (Fin p) (Fin d) ℝ => Q*W*Kᵀ) := by
  intro X Y h
  have collapse (W : Matrix (Fin p) (Fin d) ℝ) : L*(Q*W*Kᵀ)*Mᵀ = W := by
    calc
      _ = (L*Q)*W*(M*K)ᵀ := by simp only [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = W := by simp [hQ, hK]
  simpa only [collapse] using congrArg (fun S => L*S*Mᵀ) h

theorem full_product_energy_detects {U V : Type*} [Fintype U] [Fintype V]
    (Q : Matrix U (Fin p) ℝ) (K : Matrix V (Fin d) ℝ)
    (L : Matrix (Fin p) U ℝ) (M : Matrix (Fin d) V ℝ)
    (hQ : L*Q = 1) (hK : M*K = 1)
    (α : U → ℝ) (β : V → ℝ) (hα : ∀ u, 0 < α u) (hβ : ∀ v, 0 < β v)
    (W : Matrix (Fin p) (Fin d) ℝ) (hW : W ≠ 0) :
    0 < referenceEnergy (fun uv : U × V => α uv.1 * β uv.2)
      (fun uv : U × V => (Q*W*Kᵀ) uv.1 uv.2) := by
  let P (A : Matrix (Fin p) (Fin d) ℝ) (uv : U × V) := (Q*A*Kᵀ) uv.1 uv.2
  have hP : Function.Injective P := by
    intro A B hab
    apply product_grid_injective_of_left_inverses Q K L M hQ hK
    ext i j
    exact congrFun hab (i, j)
  have h0 : P 0 = 0 := by
    funext uv
    simp [P]
  exact positive_energy_from_injective_reference P hP h0 _ (fun uv => mul_pos (hα uv.1) (hβ uv.2)) W hW

end Product

section Guarantee

variable {O E I : Type*} [Fintype O] [Fintype E] [Fintype I] {p r d : ℕ}

theorem exists_invisible_low_rank_detectable
    (removed : Matrix O (Fin p) ℝ) (q : E → Fin p → ℝ)
    (a : E → ℕ) (k : (e : E) → Option (Fin (a e)) → Fin d → ℝ)
    (hr : r ≤ p - Fintype.card O) (hsmall : (∑ e, a e) < r*d)
    (P : Matrix (Fin p) (Fin d) ℝ → (I → ℝ)) (hP : Function.Injective P) (h0 : P 0 = 0)
    (weight : I → ℝ) (hw : ∀ i, 0 < weight i) :
    ∃ W : Matrix (Fin p) (Fin d) ℝ, W ≠ 0 ∧ W.rank ≤ r ∧
      (∀ e j, scoreLinear (q e) (k e j) W = scoreLinear (q e) (k e none) W) ∧
      (∀ i z, scoreLinear (removed i) z W = 0) ∧ 0 < referenceEnergy weight (P W) := by
  obtain ⟨L, hL, hnull⟩ := exists_injective_left_annihilator removed hr
  let f := anchored a (fun e => q e ᵥ* L) k
  have hdim : 0 < finrank ℝ (LinearMap.ker f) :=
    (Nat.sub_pos_of_lt hsmall).trans_le (anchored_kernel_dimension a (fun e => q e ᵥ* L) k)
  obtain ⟨A, hA⟩ := Module.finrank_pos_iff_exists_ne_zero.mp hdim
  have hA0 : A.1 ≠ 0 := by
    intro z
    exact hA (Subtype.ext z)
  have hW : L*A.1 ≠ 0 := by
    intro z
    apply hA0
    exact lift_injective L hL (by simpa using z)
  refine ⟨L*A.1, hW, lift_rank_le L A.1, ?_, omitted_scores_zero removed L hnull A.1,
    positive_energy_from_injective_reference P hP h0 weight hw _ hW⟩
  intro e j
  rw [score_lift, score_lift]
  exact (zero_anchored_iff_constant a _ k A.1).mp A.2 e j

end Guarantee

section Prediction

variable {K : Type*} [Fintype K]

noncomputable def softmax (s : K → ℝ) (i : K) : ℝ :=
  Real.exp (s i) / ∑ j, Real.exp (s j)

theorem shift_preserves_pairwise_order {K : Type*} (stock δ : K → ℝ) (c : ℝ)
    (h : ∀ i, δ i = c) (i j : K) :
    ((stock i + δ i < stock j + δ j) ↔ stock i < stock j) ∧
    ((stock i + δ i = stock j + δ j) ↔ stock i = stock j) := by
  simp [h]

theorem shift_preserves_softmax (stock δ : K → ℝ) (c : ℝ)
    (h : ∀ i, δ i = c) (i : K) :
    softmax (fun j => stock j + δ j) i = softmax stock i := by
  unfold softmax
  simp only [h, Real.exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_ne_zero _)

end Prediction

end KAM.FitJointNull
