import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Signed logit differences, residual writes and a finite cross-axis bound.
Time zero is the state immediately after the intervention. -/
namespace ResidualTransport
noncomputable section
open Finset

variable {ι : Type*} [Fintype ι]

def rms (ε : ℝ) (x : ι → ℝ) := Real.sqrt ((∑ i, (x i)^2) / Fintype.card ι + ε)
def margin (ε : ℝ) (w x : ι → ℝ) := (w ⬝ᵥ x) / rms ε x
def scale (ε : ℝ) (w n c : ι → ℝ) :=
  (w ⬝ᵥ c) * ((rms ε n)⁻¹ - (rms ε c)⁻¹)
def axis (u n c : ι → ℝ) := u ⬝ᵥ (n - c)

theorem rms_positive {ε : ℝ} (he : 0 < ε) (x : ι → ℝ) : 0 < rms ε x := by
  unfold rms
  exact Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos
    (div_nonneg (sum_nonneg fun i _ => sq_nonneg (x i)) (Nat.cast_nonneg _)) he)

/-- Native denominator first. The second term is the change in reciprocal
RMS scale evaluated at the edited numerator. -/
theorem rms_split (ε : ℝ) (w n c : ι → ℝ) :
    margin ε w n - margin ε w c =
      ((w ⬝ᵥ n) - (w ⬝ᵥ c)) / rms ε n + scale ε w n c := by
  unfold margin scale
  simp only [div_eq_mul_inv]
  ring

/-- A positive RMS divisor cannot by itself reverse the margin sign. -/
theorem same_projection_sign {ε : ℝ} (he : 0 < ε) (w n c : ι → ℝ)
    (same : w ⬝ᵥ n = w ⬝ᵥ c) :
    0 ≤ margin ε w n * margin ε w c := by
  unfold margin
  rw [same, div_mul_div_comm]
  exact div_nonneg (mul_self_nonneg _) (mul_pos (rms_positive he n) (rms_positive he c)).le

/-- Remove the signed scale term before using a bound on output discrepancy.
Here w = a • u with a positive. The conclusion is in units of projection. -/
theorem observed_axis {ε a : ℝ} (he : 0 < ε) (ha : 0 < a)
    (u n c : ι → ℝ) (d ρ : ℝ)
    (err : |d - (margin ε (a • u) n - margin ε (a • u) c)| ≤ ρ) :
    (|d - scale ε (a • u) n c| - ρ) * rms ε n / a ≤ |axis u n c| := by
  have hp := rms_positive he n
  have num : ((a • u) ⬝ᵥ n) - ((a • u) ⬝ᵥ c) = a * axis u n c := by
    rw [← dotProduct_sub, smul_dotProduct, smul_eq_mul]; rfl
  rw [rms_split, num] at err
  have h := abs_sub_le d (a * axis u n c / rms ε n + scale ε (a • u) n c) (scale ε (a • u) n c)
  rw [add_sub_cancel_right, abs_div, abs_mul, abs_of_pos ha, abs_of_pos hp] at h
  rw [div_le_iff₀ ha, mul_comm |axis u n c|, ← le_div_iff₀ hp]
  linarith

/-- An exact complement perturbation leaks only through its realized error e. -/
theorem initial_leakage (u n δ e : ι → ℝ) (unit : u ⬝ᵥ u = 1) :
    axis u n (n + (δ - (u ⬝ᵥ δ) • u) + e) = -(u ⬝ᵥ e) := by
  unfold axis
  rw [dotProduct_sub, dotProduct_add, dotProduct_add, dotProduct_sub, dotProduct_smul,
    smul_eq_mul, unit]
  ring

/-- A signed finite difference. This scalar form applies to a sequence of
mean projections as well as to an individual paired trajectory. -/
theorem some_block (x : ℕ → ℝ) {T : ℕ} (ht : 0 < T) :
    ∃ j < T, (x T - x 0) / T ≤ x (j+1) - x j := by
  have hp : (0 : ℝ) < T := by exact_mod_cast ht
  have h : (∑ _ ∈ range T, (x T - x 0) / T) ≤ ∑ i ∈ range T, (x (i+1) - x i) := by
    rw [sum_range_sub, sum_const, card_range, nsmul_eq_mul, mul_div_cancel₀ _ hp.ne']
  obtain ⟨j,hj,he⟩ := exists_le_of_sum_le (nonempty_range_iff.mpr ht.ne') h
  exact ⟨j, mem_range.mp hj, he⟩

/-- The residual skip cancels in each projected gap increment. -/
theorem residual_increment (u n c rn rc : ι → ℝ) :
    axis u (n + rn) (c + rc) - axis u n c = axis u rn rc := by
  simp only [axis, dotProduct_sub, dotProduct_add]
  ring

/-- With exactly zero initial leakage, some actual pair of states agrees
on the projected input but disagrees on the projected residual write. -/
theorem exact_crossing (u : ι → ℝ) (n c : ℕ → ι → ℝ)
    (f : ℕ → (ι → ℝ) → ι → ℝ) {T : ℕ}
    (native : ∀ i < T, n (i+1) = n i + f i (n i))
    (edit : ∀ i < T, c (i+1) = c i + f i (c i))
    (same : axis u (n 0) (c 0) = 0) (different : axis u (n T) (c T) ≠ 0) :
    ∃ j < T, axis u (n j) (c j) = 0 ∧ axis u (f j (n j)) (f j (c j)) ≠ 0 := by
  by_contra none
  have equal (k : ℕ) (hk : k ≤ T) : axis u (n k) (c k) = 0 := by
    induction k with
    | zero => exact same
    | succ k ih =>
      have prev := ih (Nat.le_of_lt hk)
      have write : axis u (f k (n k)) (f k (c k)) = 0 :=
        by_contra fun h => none ⟨k,hk,prev,h⟩
      rw [native k hk, edit k hk]
      linarith [residual_increment u (n k) (c k) (f k (n k)) (f k (c k))]
  exact different (equal T le_rfl)

/-- Match the edited state's projection to the native one. -/
def align (u n c : ι → ℝ) := c + axis u n c • u

theorem aligned (u n c : ι → ℝ) (unit : u ⬝ᵥ u = 1) :
    axis u n (align u n c) = 0 := by
  unfold align axis
  rw [dotProduct_sub, dotProduct_add, dotProduct_smul, smul_eq_mul, dotProduct_sub, unit]
  ring

/-- R bounds how much the old projected difference can grow in one step.
Any excess must enter via b. No derivatives or stochastic assumptions. -/
theorem finite_floor (x b : ℕ → ℝ) {T : ℕ} (ht : 0 < T) {R : ℝ} (hr : 0 ≤ R)
    (step : ∀ i < T, |x (i+1)| ≤ R * |x i| + |b i|) :
    ∃ j < T, (|x T| - R^T * |x 0|) / (∑ i ∈ range T, R^i) ≤ |b j| := by
  obtain ⟨j,hj,hmax⟩ := exists_max_image (range T) (fun i => |b i|)
    (nonempty_range_iff.mpr ht.ne')
  have bound (k : ℕ) (hk : k ≤ T) :
      |x k| ≤ R^k * |x 0| + (∑ i ∈ range k, R^i) * |b j| := by
    induction k with
    | zero => simp
    | succ k ih =>
      have hl : k < T := hk
      have hm : |b k| ≤ |b j| := hmax k (mem_range.mpr hl)
      refine (step k hl).trans ((add_le_add (mul_le_mul_of_nonneg_left
        (ih (Nat.le_of_lt hl)) hr) hm).trans ?_)
      rw [sum_range_succ', pow_succ, pow_zero]
      simp_rw [pow_succ, ← sum_mul]
      exact le_of_eq (by ring)
  have hs : 0 < ∑ i ∈ range T, R^i :=
    sum_pos' (fun i _ => pow_nonneg hr i) ⟨0,mem_range.mpr ht, by simp⟩
  refine ⟨j,mem_range.mp hj, (div_le_iff₀ hs).mpr ?_⟩
  linarith [bound T le_rfl]

/-- Compare residual branches at states with *equal* signed projection.
Only a bound along the specific aligned-to-edited chords is needed. -/
theorem cross_axis_floor (u : ι → ℝ) (unit : u ⬝ᵥ u = 1) (n c : ℕ → ι → ℝ)
    (f : ℕ → (ι → ℝ) → ι → ℝ) {T : ℕ} (ht : 0 < T) {L : ℝ} (hl : 0 ≤ L)
    (native : ∀ i < T, n (i+1) = n i + f i (n i))
    (edit : ∀ i < T, c (i+1) = c i + f i (c i))
    (own : ∀ i < T, |axis u (f i (align u (n i) (c i))) (f i (c i))| ≤
      L * |axis u (n i) (c i)|) :
    ∃ j < T, axis u (n j) (align u (n j) (c j)) = 0 ∧
      (|axis u (n T) (c T)| - (1+L)^T * |axis u (n 0) (c 0)|) /
      (∑ i ∈ range T, (1+L)^i) ≤ |axis u (f j (n j)) (f j (align u (n j) (c j)))| := by
  suffices step : ∀ i < T, |axis u (n (i+1)) (c (i+1))| ≤
      (1+L) * |axis u (n i) (c i)| + |axis u (f i (n i)) (f i (align u (n i) (c i)))| by
    obtain ⟨j,hj,h⟩ := finite_floor (fun i => axis u (n i) (c i))
      (fun i => axis u (f i (n i)) (f i (align u (n i) (c i)))) ht
      (show 0 ≤ 1+L by positivity) step
    exact ⟨j,hj,aligned u _ _ unit,h⟩
  intro i hi
  rw [native i hi, edit i hi]
  let v := f i (align u (n i) (c i))
  have split : axis u (n i + f i (n i)) (c i + f i (c i)) =
      (axis u (n i) (c i) + axis u v (f i (c i))) + axis u (f i (n i)) v := by
    simp only [axis, dotProduct_sub, dotProduct_add]; ring
  rw [split]
  refine (abs_add_le _ _).trans (add_le_add ?_ le_rfl)
  refine (abs_add_le _ _).trans ?_
  dsimp [v]
  linarith [own i hi]

#print axioms rms_positive
#print axioms rms_split
#print axioms same_projection_sign
#print axioms observed_axis
#print axioms initial_leakage
#print axioms some_block
#print axioms residual_increment
#print axioms exact_crossing
#print axioms aligned
#print axioms finite_floor
#print axioms cross_axis_floor

end
end ResidualTransport
