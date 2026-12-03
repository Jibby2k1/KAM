import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators InnerProductSpace

namespace KAM.ActiveRowsRank

section Gap

variable {I E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def center (rows : Finset I) (x : I → E) (a : I → ℝ) : E :=
  ∑ i ∈ rows, a i • x i

noncomputable def slack (x : I → E) (b : I → ℝ) (w : E) (i : I) : ℝ :=
  ⟪w, x i⟫_ℝ - b i

noncomputable def dual (rows : Finset I) (x : I → E) (a b : I → ℝ) : ℝ :=
  2 * (∑ i ∈ rows, a i * b i) - ‖center rows x a‖ ^ 2

/-- The exact primal-dual gap retains both distance and weighted feasibility slack. -/
theorem gap_identity (rows : Finset I) (x : I → E) (a b : I → ℝ) (w : E) :
    ‖w‖ ^ 2 - dual rows x a b =
      ‖w - center rows x a‖ ^ 2 + 2 * (∑ i ∈ rows, a i * slack x b w i) := by
  have h : ⟪w, center rows x a⟫_ℝ = ∑ i ∈ rows, a i * ⟪w, x i⟫_ℝ := by
    simp only [center, inner_sum, real_inner_smul_right]
  simp only [dual, norm_sub_sq_real, h, slack, mul_sub, Finset.sum_sub_distrib]
  ring

/-- An attained gap bound controls distance from the entire multiplier center. -/
theorem distance_le_gap (rows : Finset I) (x : I → E) (a b : I → ℝ) (w : E)
    (nonnegative : ∀ i ∈ rows, 0 ≤ a i) (feasible : ∀ i ∈ rows, 0 ≤ slack x b w i) :
    ‖w - center rows x a‖ ^ 2 ≤ ‖w‖ ^ 2 - dual rows x a b := by
  rw [gap_identity]
  have h : 0 ≤ ∑ i ∈ rows, a i * slack x b w i :=
    Finset.sum_nonneg fun i hi => mul_nonneg (nonnegative i hi) (feasible i hi)
  linarith

/-- Positive multiplier mass makes the associated individual row near-tight at a small gap. -/
theorem row_slack_le_gap (rows : Finset I) (x : I → E) (a b : I → ℝ) (w : E)
    (nonnegative : ∀ i ∈ rows, 0 ≤ a i) (feasible : ∀ i ∈ rows, 0 ≤ slack x b w i)
    (eps : ℝ) (bound : ‖w‖ ^ 2 - dual rows x a b ≤ eps)
    {i : I} (hi : i ∈ rows) (pos : 0 < a i) :
    slack x b w i ≤ eps / (2 * a i) := by
  have h : a i * slack x b w i ≤ ∑ j ∈ rows, a j * slack x b w j :=
    Finset.single_le_sum (fun j hj => mul_nonneg (nonnegative j hj) (feasible j hj)) hi
  rw [gap_identity] at bound
  apply (le_div_iff₀ (mul_pos (by norm_num) pos)).2
  nlinarith [sq_nonneg ‖w - center rows x a‖]

/-- Exact complementary slackness yields a distance penalty for every other feasible point. -/
theorem exact_certificate (rows : Finset I) (x : I → E) (a b : I → ℝ)
    (nonnegative : ∀ i ∈ rows, 0 ≤ a i)
    (tight : ∀ i ∈ rows, a i * slack x b (center rows x a) i = 0)
    (w : E) (feasible : ∀ i ∈ rows, 0 ≤ slack x b w i) :
    ‖center rows x a‖ ^ 2 + ‖w - center rows x a‖ ^ 2 ≤ ‖w‖ ^ 2 := by
  have hi := gap_identity rows x a b (center rows x a)
  simp only [sub_self, norm_zero, zero_pow (by decide : 2 ≠ 0), zero_add] at hi
  rw [Finset.sum_eq_zero tight, mul_zero] at hi
  linarith [distance_le_gap rows x a b w nonnegative feasible]

/-- Deleting arbitrary zero-weight rows preserves the exact center and unique optimum. -/
theorem delete_zero_rows_unique (all keep : Finset I) (subset : keep ⊆ all)
    (x : I → E) (a b : I → ℝ) (missing : ∀ i ∈ all, i ∉ keep → a i = 0)
    (nonnegative : ∀ i ∈ all, 0 ≤ a i)
    (center_feasible : ∀ i ∈ all, 0 ≤ slack x b (center all x a) i)
    (tight : ∀ i ∈ all, a i * slack x b (center all x a) i = 0) :
    (∀ i ∈ keep, 0 ≤ slack x b (center all x a) i) ∧
      ∀ w : E, (∀ i ∈ keep, 0 ≤ slack x b w i) →
        ‖w‖ ^ 2 ≤ ‖center all x a‖ ^ 2 → w = center all x a := by
  have same : center keep x a = center all x a := by
    unfold center
    exact Finset.sum_subset subset fun i hi hout => by rw [missing i hi hout, zero_smul]
  constructor
  · exact fun i hi => center_feasible i (subset hi)
  · intro w hw better
    have h := exact_certificate keep x a b (fun i hi => nonnegative i (subset hi))
      (fun i hi => same ▸ tight i (subset hi)) w hw
    rw [same] at h
    have z : ‖w - center all x a‖ = 0 := by
      nlinarith [norm_nonneg (w - center all x a)]
    exact sub_eq_zero.mp (norm_eq_zero.mp z)

/-- A duplicated row can divide its shadow price arbitrarily while preserving the certificate. -/
theorem same_row_split (x : E) (b p q : ℝ) (w : E) :
    (p + q) • x = p • x + q • x ∧ (p + q) * b = p * b + q * b ∧
    (p + q) * (⟪w, x⟫_ℝ - b) = p * (⟪w, x⟫_ℝ - b) + q * (⟪w, x⟫_ℝ - b) := by
  exact ⟨add_smul _ _ _, add_mul _ _ _, add_mul _ _ _⟩

end Gap

/-- A strictly slack row can force a sign while leaving the unique norm optimum unchanged. -/
theorem zero_price_can_bound_held_sign :
    (∀ x y : ℝ, 1 ≤ x → 1 ≤ x^2+y^2) ∧
    (∀ x y : ℝ, 1 ≤ x → x^2+y^2 ≤ 1 → x = 1 ∧ y = 0) ∧
    (∀ x y : ℝ, 1/2 ≤ x+y → 0 < x+y) ∧
    (1/2 : ℝ) < 1 + 0 ∧ ∃ x y : ℝ, 1 ≤ x ∧ x+y < 0 := by
  refine ⟨?_, ?_, ?_, by norm_num, 1, -2, by norm_num⟩
  · intro x y hx
    nlinarith [sq_nonneg (x-1), sq_nonneg y]
  · intro x y hx h
    have xeq : x = 1 := by nlinarith [sq_nonneg (x-1), sq_nonneg y]
    subst x
    exact ⟨rfl, by nlinarith⟩
  · intro x y h
    linarith

section SharedSpan

open Matrix

variable {I J R : Type*} [Fintype I] [Fintype J] [Fintype R]

noncomputable def compress (P : Matrix I I ℝ) (W : Matrix I J ℝ) (S : Matrix J J ℝ) :
    Matrix I J ℝ := P * W * S

noncomputable def frobSq (W : Matrix I J ℝ) : ℝ := ∑ i, ∑ j, W i j ^ 2

/-- A shared left and right projection retains each comparison with fixed query and key contrast. -/
theorem compressed_margin (P : Matrix I I ℝ) (W : Matrix I J ℝ) (S : Matrix J J ℝ)
    (q : I → ℝ) (d : J → ℝ) (hq : q ᵥ* P = q) (hd : S *ᵥ d = d) :
    q ⬝ᵥ (compress P W S *ᵥ d) = q ⬝ᵥ (W *ᵥ d) := by
  unfold compress
  rw [← mulVec_mulVec, hd, ← mulVec_mulVec, dotProduct_mulVec, hq]

/-- Cartesian compression preserves any supplied factor-width realization. -/
theorem compressed_factors (P : Matrix I I ℝ) (U : Matrix I R ℝ) (V : Matrix R J ℝ)
    (S : Matrix J J ℝ) : compress P (U * V) S = (P * U) * (V * S) := by
  simp only [compress, Matrix.mul_assoc]

/-- Each side's rank and the original rank upper-bound the compressed rank. -/
theorem compressed_rank (P : Matrix I I ℝ) (W : Matrix I J ℝ) (S : Matrix J J ℝ) :
    (compress P W S).rank ≤ W.rank ∧
    (compress P W S).rank ≤ min P.rank S.rank := by
  unfold compress
  refine ⟨(rank_mul_le_left (P * W) S).trans (rank_mul_le_right P W), le_min ?_ ?_⟩
  · exact (rank_mul_le_left (P * W) S).trans (rank_mul_le_left P W)
  · exact rank_mul_le_right (P * W) S

/-- Contractions on columns and rows cannot increase the Frobenius budget. -/
theorem compressed_frobenius (P : Matrix I I ℝ) (W : Matrix I J ℝ) (S : Matrix J J ℝ)
    (left : ∀ x : I → ℝ, (∑ i, (P *ᵥ x) i ^ 2) ≤ ∑ i, x i ^ 2)
    (right : ∀ x : J → ℝ, (∑ j, (x ᵥ* S) j ^ 2) ≤ ∑ j, x j ^ 2) :
    frobSq (compress P W S) ≤ frobSq W := by
  calc
    _ ≤ frobSq (P * W) := by
      unfold compress frobSq
      apply Finset.sum_le_sum
      intro i _
      simpa only [Matrix.vecMul, dotProduct, Matrix.mul_apply] using right (fun j => (P * W) i j)
    _ ≤ _ := by
      unfold frobSq
      rw [Finset.sum_comm (s := (Finset.univ : Finset I)),
          Finset.sum_comm (s := (Finset.univ : Finset I))]
      apply Finset.sum_le_sum
      intro j _
      simpa only [Matrix.mulVec, dotProduct, Matrix.mul_apply] using left (fun i => W i j)

end SharedSpan

section Masks

variable {I J : Type*}

noncomputable def masked (kept : I → J → Bool) (W : I → J → ℝ) (i : I) (j : J) : ℝ :=
  if kept i j then W i j else 0

def WidthOne (W : I → J → ℝ) : Prop := ∃ u : I → ℝ, ∃ v : J → ℝ, ∀ i j, W i j = u i * v j

def Rectangle (kept : I → J → Bool) : Prop :=
  ∃ rowOn : I → Bool, ∃ colOn : J → Bool, ∀ i j, kept i j = (rowOn i && colOn j)

/-- Every matrix with one factor column has vanishing two-by-two minors. -/
theorem width_one_minor {W : I → J → ℝ} (h : WidthOne W) (i x : I) (j y : J) :
    W i j * W x y = W i y * W x j := by
  obtain ⟨u, v, factors⟩ := h
  simp only [factors]
  ring

/-- Coordinate observation projection preserves all rank-one inputs exactly on rectangles. -/
theorem width_one_mask_iff_rectangle (kept : I → J → Bool) :
    (∀ W : I → J → ℝ, WidthOne W → WidthOne (masked kept W)) ↔ Rectangle kept := by
  constructor
  · intro preserves
    by_cases h : ∃ i j, kept i j = true
    · obtain ⟨i₀, j₀, on⟩ := h
      have one : WidthOne (fun (_ : I) (_ : J) => (1 : ℝ)) :=
        ⟨fun _ => 1, fun _ => 1, fun _ _ => by simp⟩
      have markers := preserves (fun _ _ => 1) one
      refine ⟨fun i => kept i j₀, fun j => kept i₀ j, ?_⟩
      intro i j
      have hminor := width_one_minor markers i i₀ j j₀
      unfold masked at hminor
      rw [if_pos on, mul_one] at hminor
      cases e1 : kept i j <;> cases e2 : kept i j₀ <;> cases e3 : kept i₀ j <;>
        simp [e1, e2, e3] at hminor ⊢
    · refine ⟨fun _ => false, fun _ => false, fun i j => ?_⟩
      cases eq : kept i j
      · rfl
      · exact (h ⟨i,j,eq⟩).elim
  · rintro ⟨r, c, rectangle⟩ W ⟨u,v,factors⟩
    refine ⟨fun i => if r i then u i else 0, fun j => if c j then v j else 0, ?_⟩
    intro i j
    cases er : r i <;> cases ec : c j <;> simp [masked, rectangle, er, ec, factors]

/-- A rectangle is exactly a product of coordinate projections, hence is safe at every rank. -/
theorem rectangle_mask_rank_le [Fintype I] [Fintype J] [DecidableEq I] [DecidableEq J]
    (kept : I → J → Bool) (W : Matrix I J ℝ) (hr : Rectangle kept) :
    Matrix.rank (masked kept W : Matrix I J ℝ) ≤ W.rank := by
  obtain ⟨r,c,rect⟩ := hr
  let P : Matrix I I ℝ := Matrix.diagonal fun i => if r i then 1 else 0
  let S : Matrix J J ℝ := Matrix.diagonal fun j => if c j then 1 else 0
  have key : (masked kept W : Matrix I J ℝ) = compress P W S := by
    ext i j
    cases er : r i <;> cases ec : c j <;>
      simp [masked, rect, compress, P, S, Matrix.diagonal_mul, Matrix.mul_diagonal, er, ec]
  rw [key]
  exact (compressed_rank P W S).1

/-- Two diagonal margins cost squared norm at least four under the rank-one minor equation. -/
theorem two_diagonal_rank_one_cost (a b c d : ℝ) (ha : 1 ≤ a) (hd : 1 ≤ d)
    (minor : a*d = b*c) : 4 ≤ a^2+b^2+c^2+d^2 := by
  have lower : 1 ≤ a*d := by nlinarith [mul_nonneg (sub_nonneg.mpr ha) (sub_nonneg.mpr hd)]
  nlinarith [sq_nonneg (a-d), sq_nonneg (b-c)]

/-- At the rank-one budget boundary the two opposite extensions are the only optima. -/
theorem two_diagonal_rank_one_optima (a b c d : ℝ) (ha : 1 ≤ a) (hd : 1 ≤ d)
    (minor : a*d = b*c) (budget : a^2+b^2+c^2+d^2 ≤ 4) :
    a = 1 ∧ d = 1 ∧ ((b = 1 ∧ c = 1) ∨ (b = -1 ∧ c = -1)) := by
  have lower : 1 ≤ a*d := by nlinarith [mul_nonneg (sub_nonneg.mpr ha) (sub_nonneg.mpr hd)]
  have a2 : 1 ≤ a^2 := by nlinarith [sq_nonneg (a-1)]
  have d2 : 1 ≤ d^2 := by nlinarith [sq_nonneg (d-1)]
  have other : 2 ≤ b^2+c^2 := by nlinarith [sq_nonneg (b-c)]
  have ae : a = 1 := by nlinarith [sq_nonneg (a-1)]
  have de : d = 1 := by nlinarith [sq_nonneg (d-1)]
  subst a
  subst d
  have eq : b = c := by nlinarith [sq_nonneg (b-c)]
  subst c
  have h : (b-1)*(b+1) = 0 := by nlinarith
  rcases mul_eq_zero.mp h with h | h
  · have hb : b = 1 := by linarith
    exact ⟨rfl, rfl, Or.inl ⟨hb, hb⟩⟩
  · have hb : b = -1 := by linarith
    exact ⟨rfl, rfl, Or.inr ⟨hb, hb⟩⟩

/-- Sharp rank-one optima of the coordinate fixture can give opposite unobserved entries. -/
theorem two_optimal_opposite_extensions :
    let plus : Fin 2 → Fin 2 → ℝ := fun _ _ => 1
    let minus : Fin 2 → Fin 2 → ℝ := fun i j => if i == j then 1 else -1
    WidthOne plus ∧ WidthOne minus ∧
    plus 0 0 = minus 0 0 ∧ plus 1 1 = minus 1 1 ∧ plus 0 1 = 1 ∧ minus 0 1 = -1 ∧
    (∑ i, ∑ j, plus i j ^ 2) = 4 ∧ (∑ i, ∑ j, minus i j ^ 2) = 4 := by
  dsimp only
  refine ⟨⟨fun _ => 1, fun _ => 1, fun _ _ => by simp⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · refine ⟨fun i => if i == 0 then 1 else -1, fun j => if j == 0 then 1 else -1, ?_⟩
    intro i j
    fin_cases i <;> fin_cases j <;> norm_num
  all_goals norm_num [Fin.sum_univ_two]

/-- A row slack at the unrestricted optimum can strictly raise the sharp rank-one norm cost. -/
theorem bounded_unobserved_entry_raises_rank_one_cost (a b c d : ℝ) (ha : 1 ≤ a) (hd : 1 ≤ d)
    (minor : a*d = b*c) (cap : b^2 ≤ 1/4) : (25/4 : ℝ) ≤ a^2+b^2+c^2+d^2 := by
  have lower : 1 ≤ b*c := by
    rw [← minor]
    nlinarith [mul_nonneg (sub_nonneg.mpr ha) (sub_nonneg.mpr hd)]
  have product : 1 ≤ b^2*c^2 := by nlinarith [sq_nonneg (b*c-1)]
  have h₀ : b ≠ 0 := by
    intro eq
    simp [eq] at lower
    linarith
  have h₁ : (17/4-b^2)*b^2 ≤ 1 := by
    have hnon := mul_nonneg (sub_nonneg.mpr cap) (sub_nonneg.mpr (show b^2 ≤ 4 by linarith))
    nlinarith
  have h₂ : (17/4-b^2)*b^2 ≤ c^2*b^2 := by
    rw [mul_comm (c^2)]
    exact h₁.trans product
  have h₃ := le_of_mul_le_mul_right h₂ (sq_pos_of_ne_zero h₀)
  nlinarith [sq_nonneg (a-1), sq_nonneg (d-1)]

theorem bounded_unobserved_entry_bound_attained :
    (1 : ℝ) * 1 = (1/2) * 2 ∧ (1/2 : ℝ)^2 = 1/4 ∧
    (1 : ℝ)^2 + (1/2)^2 + 2^2 + 1^2 = 25/4 := by norm_num

end Masks

end KAM.ActiveRowsRank
