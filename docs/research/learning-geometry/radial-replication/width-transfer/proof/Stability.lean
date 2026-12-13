import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Fixed-readout stability of log loss and relative entropy under head clamping. -/
namespace ClampStability
noncomputable section
open Real
variable {I : Type*} [Fintype I] [Nonempty I]

def partition (z : I → ℝ) : ℝ := ∑ i, exp (z i)
def prob (z : I → ℝ) (i : I) : ℝ := exp (z i) / partition z
def loss (z : I → ℝ) (i : I) : ℝ := -log (prob z i)
def kl (z v : I → ℝ) : ℝ := ∑ i, prob z i * log (prob z i / prob v i)

theorem partition_pos (z : I → ℝ) : 0 < partition z :=
  Finset.sum_pos (fun i _ => exp_pos (z i)) Finset.univ_nonempty

theorem prob_pos (z : I → ℝ) (i : I) : 0 < prob z i :=
  div_pos (exp_pos _) (partition_pos z)

theorem prob_sum (z : I → ℝ) : ∑ i, prob z i = 1 := by
  simp only [prob, div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ (partition_pos z).ne'

theorem loss_eq (z : I → ℝ) (i : I) : loss z i = log (partition z) - z i := by
  rw [loss, prob, log_div (exp_pos _).ne' (partition_pos z).ne', log_exp]
  ring

theorem partition_shift {z v : I → ℝ} {b : ℝ} (h : ∀ i, v i - z i ≤ b) :
    log (partition v) - log (partition z) ≤ b := by
  have hsum : partition v ≤ partition z * exp b := by
    unfold partition
    rw [Finset.sum_mul]
    apply Finset.sum_le_sum
    intro i _
    rw [← exp_add, exp_le_exp]
    linarith [h i]
  have hm := log_le_log (partition_pos v) hsum
  rw [log_mul (partition_pos z).ne' (exp_pos _).ne', log_exp] at hm
  linarith

theorem loss_interval {z v : I → ℝ} {a b : ℝ} (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b)
    (i : I) : a - (v i - z i) ≤ loss v i - loss z i ∧
    loss v i - loss z i ≤ b - (v i - z i) := by
  have hu := partition_shift (z := z) (v := v) (fun j => (h j).2)
  have hl := partition_shift (z := v) (v := z) (b := -a) (fun j => by linarith [(h j).1])
  rw [loss_eq, loss_eq]
  constructor <;> linarith

theorem loss_oscillation {z v : I → ℝ} {a b : ℝ} (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b)
    (i : I) : |loss v i - loss z i| ≤ b - a := by
  have ht := loss_interval h i
  exact abs_le.mpr ⟨by linarith [(h i).2, ht.1], by linarith [(h i).1, ht.2]⟩

theorem common_translation {z v : I → ℝ} {b : ℝ} (h : ∀ i, v i - z i = b) (i : I) :
    loss v i = loss z i := by
  have ht := loss_interval (z := z) (v := v) (fun j => ⟨(h j).ge, (h j).le⟩) i
  linarith [ht.1, ht.2, h i]

theorem log_ratio (z v : I → ℝ) (i : I) :
    log (prob z i / prob v i) = loss v i - loss z i := by
  rw [log_div (prob_pos z i).ne' (prob_pos v i).ne', loss, loss]
  ring

theorem kl_nonneg (z v : I → ℝ) : 0 ≤ kl z v := by
  have hl : ∑ i, (prob z i - prob v i) ≤ kl z v := by
    apply Finset.sum_le_sum
    intro i _
    have p := prob_pos z i
    have q := prob_pos v i
    have hm := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos q p)) p.le
    rw [log_div q.ne' p.ne', mul_sub _ (prob v i / prob z i) 1, mul_div_cancel₀ _ p.ne', mul_one] at hm
    rw [log_div p.ne' q.ne']
    linarith
  rwa [Finset.sum_sub_distrib, prob_sum, prob_sum, sub_self] at hl

theorem kl_oscillation {z v : I → ℝ} {a b : ℝ} (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) :
    kl z v ≤ b-a := by
  calc
    kl z v ≤ ∑ i, prob z i * (b-a) := by
      apply Finset.sum_le_sum
      intro i _
      rw [log_ratio]
      exact mul_le_mul_of_nonneg_left (le_trans (le_abs_self _) (loss_oscillation h i))
        (prob_pos z i).le
    _ = b-a := by rw [← Finset.sum_mul, prob_sum, one_mul]

theorem prob_gap {z v : I → ℝ} {a b : ℝ} (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b)
    (i : I) : prob z i - prob v i ≤ prob z i * (b-a) := by
  have p := prob_pos z i
  have q := prob_pos v i
  have h₁ := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos q p)) p.le
  rw [log_div q.ne' p.ne', mul_sub _ (prob v i / prob z i) 1, mul_div_cancel₀ _ p.ne',
    mul_one] at h₁
  have h₂ := mul_le_mul_of_nonneg_left (loss_interval h i).2 p.le
  rw [loss, loss] at h₂
  have h₃ := mul_le_mul_of_nonneg_left (h i).1 p.le
  linarith

theorem kl_quadratic {z v : I → ℝ} {a b : ℝ} (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) :
    kl z v + kl v z ≤ (b-a)^2 := by
  have hsum : ∀ (x y : I → ℝ), kl x y =
      (∑ i, prob x i * (x i - y i)) + (log (partition y) - log (partition x)) := by
    intro x y
    calc
      kl x y = ∑ i, (prob x i * (x i - y i) +
          prob x i * (log (partition y) - log (partition x))) := by
        apply Finset.sum_congr rfl
        intro i _
        rw [log_ratio, loss_eq, loss_eq]
        ring
      _ = _ := by rw [Finset.sum_add_distrib, ← Finset.sum_mul, prob_sum, one_mul]
  have hs : kl z v + kl v z = ∑ i, (prob z i - prob v i) * (b - (v i - z i)) := by
    rw [hsum, hsum]
    have he : ∑ i, (prob z i - prob v i) * (b - (v i - z i)) =
        ∑ i, ((prob z i - prob v i) * b + prob z i * (z i - v i) + prob v i * (v i - z i)) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [he, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_mul,
      Finset.sum_sub_distrib, prob_sum, prob_sum]
    ring
  rw [hs]
  calc
    _ ≤ ∑ i, prob z i * (b-a)^2 := by
      apply Finset.sum_le_sum
      intro i _
      have hw : 0 ≤ b-a := by linarith [(h i).1, (h i).2]
      calc
        _ ≤ prob z i * (b-a) * (b - (v i - z i)) :=
          mul_le_mul_of_nonneg_right (prob_gap h i) (sub_nonneg.mpr (h i).2)
        _ ≤ prob z i * (b-a) * (b-a) :=
          mul_le_mul_of_nonneg_left (by linarith [(h i).1]) (mul_nonneg (prob_pos z i).le hw)
        _ = _ := by ring
    _ = _ := by rw [← Finset.sum_mul, prob_sum, one_mul]

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

theorem clamp_bound (readout : V → I → ℝ) (x y : V) (p L shift : ℝ)
    (h : ∀ i, |readout (y + max 0 p • (x-y)) i - readout (y + p • (x-y)) i - shift| ≤
        L * ‖(y + max 0 p • (x-y)) - (y + p • (x-y))‖) (t : I) :
    let z := readout (y + p • (x-y))
    let v := readout (y + max 0 p • (x-y))
    |loss v t - loss z t| ≤ 2 * L * max 0 (-p) * ‖x-y‖ ∧
    kl z v ≤ 2 * L * max 0 (-p) * ‖x-y‖ ∧
    kl z v + kl v z ≤ (2 * L * max 0 (-p) * ‖x-y‖)^2 := by
  have e : (y + max 0 p • (x-y)) - (y + p • (x-y)) = max 0 (-p) • (x-y) := by
    rw [add_sub_add_left_eq_sub, ← sub_smul]
    have hp : max 0 p - p = max 0 (-p) := by
      rcases le_total 0 p with pos | neg
      · rw [max_eq_right pos, max_eq_left (neg_nonpos.mpr pos), sub_self]
      · rw [max_eq_left neg, max_eq_right (neg_nonneg.mpr neg), zero_sub]
    rw [hp]
  simp only [e, norm_smul, Real.norm_eq_abs, abs_of_nonneg (le_max_left (0:ℝ) (-p))] at h
  let r := L * (max 0 (-p) * ‖x-y‖)
  have hi : ∀ i, shift-r ≤ readout (y + max 0 p • (x-y)) i - readout (y + p • (x-y)) i ∧
      readout (y + max 0 p • (x-y)) i - readout (y + p • (x-y)) i ≤ shift+r := by
    intro i
    dsimp [r]
    constructor <;> linarith [(abs_le.mp (h i)).1, (abs_le.mp (h i)).2]
  dsimp only
  rw [show 2 * L * max 0 (-p) * ‖x-y‖ = shift+r-(shift-r) by dsimp [r]; ring]
  exact ⟨loss_oscillation hi t, kl_oscillation hi, kl_quadratic hi⟩

end
end ClampStability

#print axioms ClampStability.partition_pos
#print axioms ClampStability.prob_pos
#print axioms ClampStability.prob_sum
#print axioms ClampStability.loss_eq
#print axioms ClampStability.partition_shift
#print axioms ClampStability.loss_interval
#print axioms ClampStability.loss_oscillation
#print axioms ClampStability.common_translation
#print axioms ClampStability.log_ratio
#print axioms ClampStability.kl_nonneg
#print axioms ClampStability.kl_oscillation
#print axioms ClampStability.prob_gap
#print axioms ClampStability.kl_quadratic
#print axioms ClampStability.clamp_bound
