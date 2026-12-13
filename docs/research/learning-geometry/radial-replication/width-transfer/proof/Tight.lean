import Stability
import Mathlib.Tactic.FieldSimp

/-! Sharp quadratic upper bound for the Jeffreys divergence of two softmax laws. -/
namespace ClampStability
noncomputable section
open Real

def ratio (t : ℝ) : ℝ := 2*(1-exp (-t))/(1+exp (-t))

theorem ratio_rough {t : ℝ} (ht : 0 ≤ t) : ratio t ≤ t + t^2 := by
  let u := 1-exp (-t)
  have hp := exp_pos (-t)
  have hu : u ≤ t := by dsimp [u]; linarith [add_one_le_exp (-t)]
  have h0 : 0 ≤ u := by
    dsimp [u]
    linarith [exp_le_exp.mpr (neg_nonpos.mpr ht), exp_zero]
  have he : ratio t = u + u^2/(1+exp (-t)) := by
    have hd : 0 < 1+exp (-t) := by linarith
    unfold ratio u
    field_simp
    ring
  rw [he]
  apply add_le_add hu
  apply (div_le_iff₀ (by linarith : 0 < 1+exp (-t))).mpr
  nlinarith [mul_nonneg (sq_nonneg t) hp.le]

theorem ratio_double {t : ℝ} (ht : 0 ≤ t) : ratio (t+t) ≤ 2 * ratio t := by
  let e := exp (-t)
  have hp : 0 < e := exp_pos _
  have hl : 0 ≤ 1-e := by
    dsimp [e]
    linarith [exp_le_exp.mpr (neg_nonpos.mpr ht), exp_zero]
  have hc := mul_nonneg hl (sq_nonneg (1-e))
  unfold ratio
  rw [neg_add, exp_add]
  change 2*(1-e*e)/(1+e*e) ≤ 2*(2*(1-e)/(1+e))
  have h1 : 0 < 1+e := by linarith
  have h2 : 0 < 1+e*e := by nlinarith
  rw [← mul_div_assoc, div_le_div_iff₀ h2 h1]
  nlinarith only [hc]

theorem ratio_iterate (n : ℕ) {t : ℝ} (ht : 0 ≤ t) :
    ratio t ≤ t + t^2 / 2^n := by
  induction n generalizing t with
  | zero => simpa using ratio_rough ht
  | succ n ih =>
    have h := ratio_double (div_nonneg ht (by norm_num : (0:ℝ)≤2))
    rw [add_halves] at h
    refine le_trans h ?_
    calc
      _ ≤ 2*(t/2+(t/2)^2/2^n) := by linarith [ih (div_nonneg ht (by norm_num : (0:ℝ)≤2))]
      _ = _ := by rw [pow_succ]; ring

theorem ratio_le {t : ℝ} (ht : 0 ≤ t) : ratio t ≤ t := by
  by_contra! h
  have hd : 0 < ratio t - t := by linarith
  obtain ⟨n,hn⟩ := pow_unbounded_of_one_lt (t^2/(ratio t-t)) (by norm_num : (1:ℝ)<2)
  have hs : t^2 / (2:ℝ)^n < ratio t-t := by
    rw [div_lt_iff₀ (pow_pos (by norm_num : (0:ℝ)<2) n)]
    rw [div_lt_iff₀ hd] at hn
    rwa [mul_comm (ratio t - t)]
  linarith [ratio_iterate n ht]

theorem log_ratio_lower {p q : ℝ} (hq : 0 < q) (ho : q ≤ p) :
    2 * (p-q) ≤ (log p-log q)*(p+q) := by
  have hp := hq.trans_le ho
  have h := ratio_le (sub_nonneg.mpr (log_le_log hq ho))
  rw [ratio, neg_sub, exp_sub, exp_log hq, exp_log hp] at h
  have hd : 0 < 1+q/p := by linarith [div_pos hq hp]
  rw [div_le_iff₀ hd] at h
  have hm := mul_le_mul_of_nonneg_right h hp.le
  field_simp at hm
  linarith

theorem log_ratio_square {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    2*(p-q)^2 ≤ (p-q)*(log p-log q)*(p+q) := by
  rcases le_total q p with h | h
  · nlinarith only [mul_le_mul_of_nonneg_left (log_ratio_lower hq h) (sub_nonneg.mpr h)]
  · nlinarith only [mul_le_mul_of_nonneg_left (log_ratio_lower hp h) (sub_nonneg.mpr h)]

theorem centered_row {p q h d : ℝ} (hp : 0 < p) (hq : 0 < q)
    (hl : -d/2 ≤ h) (hu : h ≤ d/2) :
    4 * ((p-q)*h) ≤ 2 * ((p-q)*(log p-log q)) + (p+q)*(d^2/4) := by
  have hs : 0 < p+q := add_pos hp hq
  have hh : h^2 ≤ d^2/4 := by nlinarith
  apply le_of_mul_le_mul_left _ hs
  nlinarith only [log_ratio_square hp hq, sq_nonneg (2*(p-q)-(p+q)*h),
    mul_le_mul_of_nonneg_left hh (sq_nonneg (p+q))]

variable {I : Type*} [Fintype I] [Nonempty I]

theorem sym_log_eq (z v : I → ℝ) :
    kl z v + kl v z = ∑ i, (prob z i - prob v i) * (log (prob z i) - log (prob v i)) := by
  rw [kl, kl, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  have hp := (prob_pos z i).ne'
  have hq := (prob_pos v i).ne'
  rw [log_div hp hq, log_div hq hp]
  ring

theorem sym_center (z v : I → ℝ) (m : ℝ) :
    kl z v + kl v z = ∑ i, (prob z i - prob v i) * (m - (v i - z i)) := by
  rw [sym_log_eq]
  let shift := log (partition v) - log (partition z) - m
  calc
    _ = ∑ i, ((prob z i - prob v i) * (m - (v i - z i)) + (prob z i - prob v i)*shift) := by
      apply Finset.sum_congr rfl
      intro i _
      have h := log_ratio z v i
      rw [log_div (prob_pos z i).ne' (prob_pos v i).ne', loss_eq, loss_eq] at h
      rw [h]
      dsimp [shift]
      ring
    _ = _ := by
      rw [Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib, prob_sum,
        prob_sum, sub_self, zero_mul, add_zero]

theorem kl_quarter {z v : I → ℝ} {a b : ℝ}
    (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) :
    kl z v + kl v z ≤ (b-a)^2 / 4 := by
  have hsum := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
    centered_row (p := prob z i) (q := prob v i) (d := b-a) (h := (a+b)/2-(v i-z i))
      (prob_pos z i) (prob_pos v i) (by linarith [(h i).2]) (by linarith [(h i).1]))
  rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul,
    Finset.sum_add_distrib, prob_sum, prob_sum, ← sym_log_eq, ← sym_center] at hsum
  linarith

def binary (t : ℝ) (i : Bool) : ℝ := if i then t else 0

theorem binary_sym (t : ℝ) :
    kl (binary t) (fun i => binary t (!i)) + kl (fun i => binary t (!i)) (binary t) =
      2*t*(exp t-1)/(exp t+1) := by
  rw [sym_center _ _ 0]
  simp [prob, partition, binary]
  have hp := exp_pos t
  have h₁ : 0 < 1 + exp t := by linarith
  have h₂ : 0 < exp t + 1 := by linarith
  field_simp
  ring

theorem binary_lower {t : ℝ} (ht : 0 < t) :
    t^2 / (1+t/2) ≤ 2*t*(exp t-1)/(exp t+1) := by
  have h₁ : 0 < 1+t/2 := by linarith
  have h₂ : 0 < exp t + 1 := by linarith [exp_pos t]
  rw [div_le_div_iff₀ h₁ h₂]
  nlinarith only [mul_le_mul_of_nonneg_left (add_one_le_exp t) ht.le]

theorem quarter_optimal {k : ℝ} (hk : k < 1/4) :
    ∃ (z v : Bool → ℝ) (a b : ℝ), (∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) ∧
      k * (b-a)^2 < kl z v + kl v z := by
  let t := 1-4*k
  have ht : 0 < t := by dsimp [t]; linarith
  refine ⟨binary t, fun i => binary t (!i), -t, t, ?_, ?_⟩
  · intro i
    cases i <;> simp [binary] <;> linarith
  · rw [binary_sym]
    refine lt_of_lt_of_le ?_ (binary_lower ht)
    rw [lt_div_iff₀ (by linarith : 0 < 1+t/2)]
    have hc : 4*k*(1+t/2) < 1 := by
      have hx : 4*k = 1-t := by dsimp [t]; ring
      rw [hx]
      nlinarith
    nlinarith only [mul_lt_mul_of_pos_right hc (pow_pos ht 2)]

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

theorem clamp_quarter (readout : V → I → ℝ) (x y : V) (p L shift : ℝ)
    (h : ∀ i, |readout (y + max 0 p • (x-y)) i - readout (y + p • (x-y)) i - shift| ≤
        L * ‖(y + max 0 p • (x-y)) - (y + p • (x-y))‖) :
    let z := readout (y + p • (x-y))
    let v := readout (y + max 0 p • (x-y))
    kl z v + kl v z ≤ (L * max 0 (-p) * ‖x-y‖)^2 := by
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
  refine le_trans (kl_quarter hi) (le_of_eq ?_)
  dsimp [r]
  ring

end
end ClampStability

#print axioms ClampStability.ratio_rough
#print axioms ClampStability.ratio_double
#print axioms ClampStability.ratio_iterate
#print axioms ClampStability.ratio_le
#print axioms ClampStability.log_ratio_lower
#print axioms ClampStability.log_ratio_square
#print axioms ClampStability.centered_row
#print axioms ClampStability.sym_log_eq
#print axioms ClampStability.sym_center
#print axioms ClampStability.kl_quarter
#print axioms ClampStability.binary_sym
#print axioms ClampStability.binary_lower
#print axioms ClampStability.quarter_optimal
#print axioms ClampStability.clamp_quarter
