import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace KAM.RobustWriteGap

open scoped BigOperators

variable {I E : Type*} [Fintype I] [NormedAddCommGroup E] [NormedSpace ℝ E]

def write (p : I → ℝ) (v : I → E) : E := ∑ i, p i • v i

theorem write_drift (p r : I → ℝ) (v v' : I → E) (radius drift : ℝ)
    (hr : ∀ i, 0 ≤ r i) (hrsum : ∑ i, r i = 1)
    (hv : ∀ i, ‖v i‖ ≤ radius) (he : ∀ i, ‖v i - v' i‖ ≤ drift) :
    ‖write p v - write r v'‖ ≤ radius * (∑ i, |p i - r i|) + drift := by
  have split : write p v - write r v' =
      (∑ i, (p i - r i) • v i) + ∑ i, r i • (v i - v' i) := by
    unfold write
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    simp only [sub_smul, smul_sub]
    abel
  rw [split]
  have a : ‖∑ i, (p i - r i) • v i‖ ≤ (∑ i, |p i - r i|) * radius := by
    refine (norm_sum_le _ _).trans ?_
    rw [Finset.sum_mul]
    apply Finset.sum_le_sum
    intro i _
    rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (hv i) (abs_nonneg _)
  have b : ‖∑ i, r i • (v i - v' i)‖ ≤ drift := by
    refine (norm_sum_le _ _).trans ?_
    calc
      _ ≤ ∑ i, r i * drift := by
        apply Finset.sum_le_sum
        intro i _
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hr i)]
        exact mul_le_mul_of_nonneg_left (he i) (hr i)
      _ = drift := by rw [← Finset.sum_mul, hrsum, one_mul]
  exact (norm_add_le _ _).trans (by simpa only [mul_comm radius] using add_le_add a b)

omit [NormedSpace ℝ E] in
theorem gap_survives {Q : Type*} (target target' : E) (reference edited : Q → E)
    (gap targetError writeError : ℝ)
    (original : ∀ q, gap ≤ ‖target - reference q‖)
    (targetBound : ‖target - target'‖ ≤ targetError)
    (writeBound : ∀ q, ‖edited q - reference q‖ ≤ writeError)
    (q : Q) : gap - targetError - writeError ≤ ‖target' - edited q‖ := by
  have decomp : target - reference q =
      (target - target') + ((target' - edited q) + (edited q - reference q)) := by abel
  have bounds := (norm_add_le (target - target') ((target' - edited q) + (edited q - reference q))).trans
    (add_le_add targetBound ((norm_add_le _ _).trans
      (add_le_add le_rfl (writeBound q))))
  have old := original q
  rw [decomp] at old
  linarith

noncomputable def tilt (p d : I → ℝ) (i : I) : ℝ :=
  p i * Real.exp (d i) / ∑ j, p j * Real.exp (d j)

theorem tilt_ratio (p d : I → ℝ) (osc : ℝ) (hp : ∀ i, 0 ≤ p i)
    (hs : ∑ i, p i = 1) (hd : ∀ i j, d i - d j ≤ osc) (i : I) :
    tilt p d i ≤ Real.exp osc * p i ∧ p i ≤ Real.exp osc * tilt p d i := by
  let z : ℝ := ∑ j, p j * Real.exp (d j)
  obtain ⟨j, hj, hjp⟩ : ∃ j ∈ Finset.univ, 0 < p j := by
    by_contra hn
    push_neg at hn
    have hzero : (∑ j, p j) = 0 := Finset.sum_eq_zero fun j hj => le_antisymm (hn j hj) (hp j)
    linarith
  have hz : 0 < z := lt_of_lt_of_le (mul_pos hjp (Real.exp_pos _))
    (Finset.single_le_sum (fun j _ => mul_nonneg (hp j) (Real.exp_pos _).le) hj)
  have transfer (x y : I) : Real.exp (d x) ≤ Real.exp osc * Real.exp (d y) := by
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    linarith only [hd x y]
  have hi : Real.exp (d i) ≤ Real.exp osc * z := by
    calc
      _ = ∑ j, p j * Real.exp (d i) := by rw [← Finset.sum_mul, hs, one_mul]
      _ ≤ ∑ j, p j * (Real.exp osc * Real.exp (d j)) :=
        Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (transfer i j) (hp j)
      _ = Real.exp osc * z := by simp only [z, Finset.mul_sum, mul_left_comm]
  have hj' : z ≤ Real.exp osc * Real.exp (d i) := by
    calc
      z ≤ ∑ j, p j * (Real.exp osc * Real.exp (d i)) :=
        Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (transfer j i) (hp j)
      _ = _ := by rw [← Finset.sum_mul, hs, one_mul]
  change p i * Real.exp (d i) / z ≤ Real.exp osc * p i ∧
    p i ≤ Real.exp osc * (p i * Real.exp (d i) / z)
  constructor
  · apply (div_le_iff₀ hz).mpr
    simpa only [mul_left_comm (p i), mul_assoc] using mul_le_mul_of_nonneg_left hi (hp i)
  · rw [← mul_div_assoc]
    apply (le_div_iff₀ hz).mpr
    simpa only [mul_left_comm (p i), mul_assoc] using mul_le_mul_of_nonneg_left hj' (hp i)

theorem tilt_l1 (p d : I → ℝ) (osc : ℝ) (hn : 0 ≤ osc) (hp : ∀ i, 0 ≤ p i)
    (hs : ∑ i, p i = 1) (hd : ∀ i j, d i - d j ≤ osc) :
    (∑ i, |p i - tilt p d i|) ≤ Real.exp osc - 1 := by
  have hfac : 0 ≤ Real.exp osc - 1 := by
    rw [← Real.exp_zero]
    exact sub_nonneg.mpr (Real.exp_le_exp.mpr hn)
  calc
    _ ≤ ∑ i, p i * (Real.exp osc - 1) := by
      apply Finset.sum_le_sum
      intro i _
      obtain ⟨a,b⟩ := tilt_ratio p d osc hp hs hd i
      by_cases h : p i ≤ tilt p d i
      · rw [abs_of_nonpos (sub_nonpos.mpr h)]
        linarith
      · have w := mul_le_mul_of_nonneg_right (le_of_lt (lt_of_not_ge h)) hfac
        rw [abs_of_nonneg (sub_nonneg.mpr (le_of_lt (lt_of_not_ge h)))]
        linarith
    _ = _ := by rw [← Finset.sum_mul, hs, one_mul]

theorem tilt_write_drift (p d : I → ℝ) (v v' : I → E) (osc radius drift : ℝ)
    (ho : 0 ≤ osc) (hr : 0 ≤ radius) (hp : ∀ i, 0 ≤ p i)
    (hs : ∑ i, p i = 1) (hd : ∀ i j, d i - d j ≤ osc)
    (hv : ∀ i, ‖v i‖ ≤ radius) (he : ∀ i, ‖v i - v' i‖ ≤ drift) :
    ‖write p v - write (tilt p d) v'‖ ≤ radius * (Real.exp osc - 1) + drift := by
  let z : ℝ := ∑ i, p i * Real.exp (d i)
  have hnonneg : ∀ i, 0 ≤ tilt p d i := fun i =>
    div_nonneg (mul_nonneg (hp i) (Real.exp_pos _).le)
      (Finset.sum_nonneg fun j _ => mul_nonneg (hp j) (Real.exp_pos _).le)
  obtain ⟨j, hj, hjp⟩ : ∃ j ∈ Finset.univ, 0 < p j := by
    by_contra hn
    push_neg at hn
    have hzero : (∑ j, p j) = 0 := Finset.sum_eq_zero fun j hj => le_antisymm (hn j hj) (hp j)
    linarith
  have hz : 0 < z := lt_of_lt_of_le (mul_pos hjp (Real.exp_pos _))
    (Finset.single_le_sum (fun j _ => mul_nonneg (hp j) (Real.exp_pos _).le) hj)
  have hsum : ∑ i, tilt p d i = 1 := by
    simp only [tilt, div_eq_mul_inv, ← Finset.sum_mul]
    exact mul_inv_cancel₀ hz.ne'
  exact (write_drift p (tilt p d) v v' radius drift hnonneg hsum hv he).trans
    (add_le_add_right (mul_le_mul_of_nonneg_left (tilt_l1 p d osc ho hp hs hd) hr) _)

omit [NormedSpace ℝ E] in
theorem mixed_write_drift {F : Type*} [NormedAddCommGroup F]
    (old new : I → E) (mix mix' : I → E → F) (localError gain mixingError : I → ℝ)
    (hlocal : ∀ i, ‖old i - new i‖ ≤ localError i)
    (hgain : ∀ i, 0 ≤ gain i)
    (hlip : ∀ i x y, ‖mix i x - mix i y‖ ≤ gain i * ‖x - y‖)
    (hmix : ∀ i, ‖mix i (new i) - mix' i (new i)‖ ≤ mixingError i) :
    ‖(∑ i, mix i (old i)) - ∑ i, mix' i (new i)‖ ≤
      ∑ i, (gain i * localError i + mixingError i) := by
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
  intro i _
  rw [show mix i (old i) - mix' i (new i) =
      (mix i (old i) - mix i (new i)) + (mix i (new i) - mix' i (new i)) by abel]
  exact (norm_add_le _ _).trans (add_le_add
    ((hlip i _ _).trans (mul_le_mul_of_nonneg_left (hlocal i) (hgain i))) (hmix i))

noncomputable def twoSlotWrite (step query : ℝ) : ℝ :=
  Real.exp (query * step) / (1 + Real.exp (query * step))

theorem arbitrarily_close_keys_remove_unbounded_gap (ε : ℝ) (h : 0 < ε) :
    ∃ step query : ℝ, 0 < step ∧ step < ε ∧
      (∀ oldQuery, |(3 / 4 : ℝ) - twoSlotWrite 0 oldQuery| = 1 / 4) ∧
      twoSlotWrite step query = 3 / 4 := by
  refine ⟨ε/2, Real.log 3 / (ε/2), by linarith, by linarith, ?_, ?_⟩
  · intro oldQuery
    norm_num [twoSlotWrite]
  · have stepPos : 0 < ε / 2 := by linarith
    rw [twoSlotWrite, div_mul_cancel₀ _ stepPos.ne', Real.exp_log (by norm_num : (0 : ℝ) < 3)]
    norm_num

end KAM.RobustWriteGap
