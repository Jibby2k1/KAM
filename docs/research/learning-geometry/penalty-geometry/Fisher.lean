import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Finite weighted least squares in the raw attention Fisher geometry. -/
namespace Fisher
noncomputable section
open Finset
variable {I : Type*} [Fintype I]

def gram (p x y : I → ℝ) := ∑ i, p i * x i * y i
def err (p x y : I → ℝ) (t : ℝ) := ∑ i, p i * (x i - t * y i)^2
def slope (p x y : I → ℝ) := gram p x y / gram p y y
def D (p x y : I → ℝ) := gram p x x - gram p x y ^ 2 / gram p y y

variable {p : I → ℝ} (hp : ∀ i, 0 ≤ p i) (x y : I → ℝ)
theorem expand (t : ℝ) : err p x y t =
    gram p x x - 2 * t * gram p x y + t^2 * gram p y y := by
  unfold err gram
  rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intros
  ring

include hp
theorem err_nonneg (t : ℝ) : 0 ≤ err p x y t :=
  sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)

theorem err_zero (t : ℝ) : err p x y t = 0 ↔ ∀ i, 0 < p i → x i = t * y i := by
  unfold err
  rw [sum_eq_zero_iff_of_nonneg (fun i _ => mul_nonneg (hp i) (sq_nonneg _))]
  constructor
  · intro h i hi
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp ((mul_eq_zero.mp (h i (mem_univ _))).resolve_left hi.ne'))
  · intro h i _
    rcases (hp i).eq_or_lt with h0|h0
    · simp [← h0]
    · simp [h i h0]

theorem norm_nonneg : 0 ≤ gram p y y := by
  simpa [expand] using err_nonneg hp y y 0

theorem zero_norm (h : gram p y y = 0) : gram p x y = 0 := by
  have hy := (err_zero hp y y 0).mp (by simp [expand, h])
  apply sum_eq_zero
  intro i _
  rcases (hp i).eq_or_lt with h0|h0
  · simp [← h0]
  · have hi : y i = 0 := by simpa using hy i h0
    simp [hi]

theorem orthogonal : ∑ i, p i * (x i - slope p x y * y i) * y i = 0 := by
  have h : ∑ i, p i * (x i - slope p x y * y i) * y i =
      gram p x y - slope p x y * gram p y y := by
    unfold gram
    rw [mul_sum, ← sum_sub_distrib]
    apply sum_congr rfl
    intros
    ring
  rw [h]
  by_cases hy : gram p y y = 0
  · simp [hy, zero_norm hp x y hy]
  · simp [slope,hy]

theorem projection (t : ℝ) : err p x y t =
    D p x y + gram p y y * (t - slope p x y)^2 := by
  rw [expand]
  unfold D slope
  by_cases hy : gram p y y = 0
  · simp [hy,zero_norm hp x y hy]
  · field_simp
    ring

theorem attained : err p x y (slope p x y) = D p x y := by
  rw [projection hp]
  ring

theorem D_nonneg : 0 ≤ D p x y := by
  rw [← attained hp]
  exact err_nonneg hp x y _

theorem D_le_err (t : ℝ) : D p x y ≤ err p x y t := by
  rw [projection hp]
  exact le_add_of_nonneg_right (mul_nonneg (norm_nonneg hp y) (sq_nonneg _))

theorem optimal_iff (t : ℝ) : err p x y t = D p x y ↔
    gram p y y = 0 ∨ t = slope p x y := by
  rw [projection hp, add_eq_left, mul_eq_zero, sq_eq_zero_iff, sub_eq_zero]

theorem D_eq_zero : D p x y = 0 ↔ ∃ t : ℝ, ∀ i, 0 < p i → x i = t * y i := by
  constructor
  · intro h
    exact ⟨_,(err_zero hp x y _).mp ((attained hp x y).trans h)⟩
  · rintro ⟨t,ht⟩
    exact le_antisymm ((D_le_err hp x y t).trans_eq ((err_zero hp x y t).mpr ht)) (D_nonneg hp x y)
omit hp

theorem pair_covariance (q u v : I → ℝ) (hq : ∑ i, q i = 1) :
    (∑ i, ∑ j, q i * q j / 2 * (u i - u j) * (v i - v j)) =
    (∑ i, q i * u i * v i) - (∑ i, q i * u i) * (∑ i, q i * v i) := by
  calc
    _ = ∑ i, ∑ j, ((q i * u i * v i) * q j + q i * (q j * u j * v j)
         - (q i * u i) * (q j * v j) - (q i * v i) * (q j * u j)) / 2 := by
      apply sum_congr rfl
      intro i _
      apply sum_congr rfl
      intro j _
      ring
    _ = _ := by
      simp only [div_eq_mul_inv, ← sum_mul, sum_add_distrib, sum_sub_distrib, ← mul_sum, hq,
         mul_one, ← sum_mul]
      ring

variable {R K : Type*} [Fintype R] [Fintype K]
def mass (a : R → ℝ) (q : R → K → ℝ) (s : R × K × K) :=
  a s.1 * (q s.1 s.2.1 * q s.1 s.2.2 / 2)
def gap (v : R → K → ℝ) (s : R × K × K) := v s.1 s.2.1 - v s.1 s.2.2

theorem pooled (a : R → ℝ) (q v w : R → K → ℝ) (hq : ∀ r, ∑ i, q r i = 1) :
    gram (mass a q) (gap v) (gap w) =
      ∑ r, a r * ((∑ i, q r i * v r i * w r i) - (∑ i, q r i * v r i) * (∑ i, q r i * w r i)) := by
  unfold gram
  rw [Fintype.sum_prod_type]
  apply sum_congr rfl
  intro r _
  rw [Fintype.sum_prod_type, ← pair_covariance _ _ _ (hq r),mul_sum]
  apply sum_congr rfl
  intro i _
  rw [mul_sum]
  apply sum_congr rfl
  intro j _
  simp only [mass,gap]
  ring

theorem shared_rule (a : R → ℝ) (q v w : R → K → ℝ)
    (ha : ∀ r, 0 < a r) (hn : ∀ r i, 0 ≤ q r i) (hq : ∀ r, ∑ i, q r i = 1) :
    D (mass a q) (gap v) (gap w) = 0 ↔
      ∃ t : ℝ, ∀ r, ∃ c : ℝ, ∀ i, 0 < q r i → v r i = t * w r i + c := by
  have h : ∀ s, 0 ≤ mass a q s := fun s => mul_nonneg (ha s.1).le
    (div_nonneg (mul_nonneg (hn _ _) (hn _ _)) (by norm_num))
  rw [D_eq_zero h]
  constructor
  · rintro ⟨t,ht⟩
    refine ⟨t,fun r => ?_⟩
    have hsome : ∃ j, 0 < q r j := by
      by_contra he
      have hzero : ∑ i, q r i = 0 := sum_eq_zero fun i _ =>
        le_antisymm (le_of_not_gt fun hi => he ⟨i,hi⟩) (hn r i)
      rw [hq] at hzero
      exact one_ne_zero hzero
    obtain ⟨j,hj⟩ := hsome
    refine ⟨v r j - t*w r j,fun i hi => ?_⟩
    have hgap := ht (r,i,j) (mul_pos (ha r) (div_pos (mul_pos hi hj) (by norm_num)))
    simp only [gap] at hgap
    linarith
  · rintro ⟨t,ht⟩
    refine ⟨t,?_⟩
    rintro ⟨r,i,j⟩ hs
    simp only [mass] at hs
    obtain ⟨c,hc⟩ := ht r
    have pos (idx : K) (e : idx=i ∨ idx=j) : 0 < q r idx := by
      rcases (hn r idx).eq_or_lt with h0|h0
      · rcases e with rfl|rfl <;> simp [← h0] at hs
      · exact h0
    simp only [gap,hc i (pos i (.inl rfl)),hc j (pos j (.inr rfl))]
    ring

theorem binary_conflict (b : ℝ) (hb : 0 < b) :
    (∃ u : ℝ, b * (-1 - u)^2 = 0) ∧ (∃ u : ℝ, b * (-3 - u)^2 = 0) ∧
    (∀ u : ℝ, (b * (-1 - u)^2 + b * (-3 - u)^2) / 2 = b + b * (u+2)^2) ∧
    (∀ u : ℝ, 0 < (b * (-1 - u)^2 + b * (-3 - u)^2) / 2) := by
  refine ⟨⟨-1,by ring⟩,⟨-3,by ring⟩,fun u => by ring,fun u => ?_⟩
  nlinarith [mul_nonneg hb.le (sq_nonneg (u+2))]

/-- Each binary row contributes weight pᵢ times (xᵢ - t yᵢ)².
The best fit still pays for disagreement between row-specific slopes. -/
theorem pooled_disagreement (h : 0 < gram p y y) (r : I → ℝ)
    (hx : ∀ i, x i = y i * r i) :
    D p x y = (∑ i, ∑ j, (p i * y i * y i) * (p j * y j * y j) *
      (r i - r j)^2) / (2 * gram p y y) := by
  let a := fun i => p i * y i * y i
  have h0 : ∑ i, a i = gram p y y := rfl
  have h1 : ∑ i, a i * r i = gram p x y := by
    apply sum_congr rfl
    intro i _
    simp only [a,hx]
    ring
  have h2 : ∑ i, a i * (r i)^2 = gram p x x := by
    apply sum_congr rfl
    intro i _
    simp only [a,hx]
    ring
  have key : ∑ i, ∑ j, a i * a j * (r i - r j)^2 =
      2 * (gram p y y * gram p x x - gram p x y ^ 2) := by
    calc
      _ = ∑ i, ∑ j, (a i * (r i)^2 * a j + a i * (a j * (r j)^2)
          - 2 * (a i * r i) * (a j * r j)) := by
        apply sum_congr rfl
        intro i _
        apply sum_congr rfl
        intro j _
        ring
      _ = _ := by
        simp only [sum_sub_distrib, sum_add_distrib, ← mul_sum, h0, h1, h2, ← sum_mul]
        ring
  change D p x y = (∑ i, ∑ j, a i * a j * (r i - r j)^2) / _
  rw [key]
  unfold D
  field_simp

/-- A constant change of units in the penalty direction rescales the residual. -/
theorem rescale_D (c : ℝ) :
    D p (fun i => c*x i) y = c^2 * D p x y := by
  have hv : gram p (fun i => c*x i) (fun i => c*x i) = c^2 * gram p x x := by
    unfold gram
    rw [mul_sum]
    apply sum_congr rfl
    intros
    ring
  have hc : gram p (fun i => c*x i) y = c * gram p x y := by
    unfold gram
    rw [mul_sum]
    apply sum_congr rfl
    intros
    ring
  unfold D
  rw [hv,hc]
  ring
-- END
#print axioms expand
#print axioms err_nonneg
#print axioms err_zero
#print axioms norm_nonneg
#print axioms zero_norm
#print axioms orthogonal
#print axioms projection
#print axioms attained
#print axioms D_nonneg
#print axioms D_le_err
#print axioms optimal_iff
#print axioms D_eq_zero
#print axioms pair_covariance
#print axioms pooled
#print axioms shared_rule
#print axioms binary_conflict
#print axioms pooled_disagreement
#print axioms rescale_D
end
end Fisher
