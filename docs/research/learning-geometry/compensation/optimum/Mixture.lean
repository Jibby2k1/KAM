import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Data.Fintype.BigOperators

noncomputable section
namespace Memory
open Finset
variable {I : Type} [Fintype I]

def candidate (q b : I → ℝ) (c : ℝ) (i : I) : ℝ := max (b i) (c * q i)

theorem normalized (q b : I → ℝ) (hq : ∑ i, q i = 1)
    (hb : ∀ i, 0 ≤ b i) (ha : ∑ i, b i < 1) :
    ∃ c : ℝ, 0 < c ∧ c ≤ 1 ∧ ∑ i, candidate q b c i = 1 := by
  let F := fun t : ℝ => ∑ i, candidate q b t i
  have cont : Continuous F :=
    continuous_finset_sum univ fun i _ =>
      continuous_const.max (continuous_id.mul continuous_const)
  have lo : F 0 < 1 := by
    simp only [F, candidate, zero_mul, max_eq_left (hb _)]
    exact ha
  have hi : 1 ≤ F 1 := by
    refine le_trans hq.ge ?_
    exact sum_le_sum fun i _ => by simp [candidate]
  obtain ⟨c, h, e⟩ := intermediate_value_Icc (zero_le_one : (0:ℝ) ≤ 1)
    cont.continuousOn (show (1:ℝ) ∈ Set.Icc (F 0) (F 1) from ⟨lo.le, hi⟩)
  refine ⟨c, lt_of_le_of_ne h.1 ?_, h.2, e⟩
  intro he
  rw [← he] at e
  exact lo.ne e

theorem upper (q b c r : ℝ) (hc : 0 < c) (hr : b ≤ r) (hq : 0 < q) :
    q * (r / max b (c*q) - 1) ≤ (r - max b (c*q)) / c := by
  have hp := mul_pos hc hq
  rcases le_total b (c*q) with h|h
  · rw [max_eq_right h]
    apply le_of_eq
    field_simp
  · rw [max_eq_left h]
    have hpos := lt_of_lt_of_le hp h
    have H := mul_le_mul_of_nonneg_right h (sub_nonneg.mpr hr)
    field_simp
    rw [div_le_div_iff₀ hpos hc]
    linarith only [H]

theorem optimum (q b : I → ℝ) (c : ℝ) (hc : 0 < c) (hq : ∀ i, 0 < q i)
    (hs : ∑ i, candidate q b c i = 1) (r : I → ℝ) (hr : ∀ i, b i ≤ r i)
    (hp : ∀ i, 0 < r i) (hsr : ∑ i, r i = 1) (hne : r ≠ candidate q b c) :
    ∑ i, q i * Real.log (r i) < ∑ i, q i * Real.log (candidate q b c i) := by
  let u := candidate q b c
  have hu (i : I) : 0 < u i := lt_of_lt_of_le (mul_pos hc (hq i)) (le_max_right _ _)
  have D (i : I) : q i * Real.log (r i) - q i * Real.log (u i) =
      q i * Real.log (r i / u i) := by
    rw [Real.log_div (hp i).ne' (hu i).ne', mul_sub]
  have e : ∑ i, (r i - u i) / c = 0 := by
    simp only [div_eq_mul_inv]
    rw [← sum_mul, sum_sub_distrib, hsr, show ∑ i, u i = 1 from hs, sub_self, zero_mul]
  rw [← sub_neg, ← sum_sub_distrib, ← e]
  apply sum_lt_sum
  · intro i _
    rw [D]
    exact le_trans (mul_le_mul_of_nonneg_left
      (Real.log_le_sub_one_of_pos (div_pos (hp i) (hu i))) (hq i).le)
      (upper _ _ _ _ hc (hr i) (hq i))
  · obtain ⟨i, hi⟩ := Function.ne_iff.mp hne
    refine ⟨i, mem_univ _, ?_⟩
    rw [D]
    have diff : r i / u i ≠ 1 := mt (div_eq_one_iff_eq (hu i).ne').mp hi
    exact lt_of_lt_of_le (mul_lt_mul_of_pos_left
      (Real.log_lt_sub_one_of_pos (div_pos (hp i) (hu i)) diff) (hq i))
      (upper _ _ _ _ hc (hr i) (hq i))

theorem unchanged (q v : I → ℝ) (a c : ℝ) (ha : 0 < a) (hao : a < 1)
    (hq : ∀ i, 0 < q i) (hs : ∑ i, q i = 1) (hv : ∑ i, v i = 1)
    (eq : ∀ i, (1-a)*q i + a*v i = candidate q (fun j => a*v j) c i) :
    v = q := by
  have h (i : I) : (1-a)*q i + a*v i = c*q i := by
    have k := eq i
    unfold candidate at k
    have hh := mul_pos (sub_pos.mpr hao) (hq i)
    rcases le_total (a*v i) (c*q i) with le|le
    · rwa [max_eq_right le] at k
    · rw [max_eq_left le] at k
      linarith
  have H := sum_congr (s₁:=univ) rfl (fun i _ => h i)
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum, hs, hv] at H
  have one : c = 1 := by linarith
  funext i
  have t := h i
  rw [one] at t
  apply mul_left_cancel₀ ha.ne'
  linarith

theorem base (b r : I → ℝ) (hr : ∀ i, b i ≤ r i) (ha : ∑ i, b i < 1)
    (hs : ∑ i, r i = 1) :
    let a := ∑ i, b i
    let p : I → ℝ := fun i => (r i - b i) / (1 - a)
    (∀ i, 0 ≤ p i) ∧ (∑ i, p i = 1) ∧ (∀ i, (1 - a) * p i + b i = r i) := by
  have h := sub_pos.mpr ha
  refine ⟨fun i => div_nonneg (sub_nonneg.mpr (hr i)) h.le, ?_, ?_⟩
  · simp only [div_eq_mul_inv]
    rw [← sum_mul, sum_sub_distrib, hs, mul_inv_cancel₀ h.ne']
  · intro i
    dsimp
    field_simp
    ring

omit [Fintype I] in
theorem calibrated (q : I → ℝ) {a : ℝ} (ha : a < 1) (hq : ∀ i, 0 < q i) :
    ∀ i, (1-a)*q i + a*q i = candidate q (fun j => a*q j) 1 i := by
  intro i
  have h := mul_le_mul_of_nonneg_right ha.le (hq i).le
  unfold candidate
  rw [max_eq_right h]
  ring

theorem reversal :
    let a : ℝ := 3/20
    let q : ℝ := 11/20
    let p : ℝ := 8/17
    p < 1/2 ∧ 1/2 < q ∧ (1-a)*p+a = q ∧ (1-a)*(1-p) = 1-q := by
  norm_num

#print axioms base
#print axioms calibrated
#print axioms reversal
#print axioms normalized
#print axioms upper
#print axioms optimum
#print axioms unchanged
end Memory
