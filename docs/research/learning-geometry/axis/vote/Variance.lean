import Donor

open Equiv Finset Routing
noncomputable section
namespace Donor

attribute [local instance] Routing.permutations
variable {I : Type*} [Fintype I]

def moment (b : I → ℝ) := avg (fun i => b i * b i)
def variance (b : I → ℝ) := avg (fun i => (b i - avg b)^2)

theorem variance_eq (b : I → ℝ) : variance b = moment b - (avg b)^2 := by
  rcases isEmpty_or_nonempty I with h | h
  · simp [variance, moment, avg]
  · have eq (i : I) : (b i - avg b)^2 = (b i * b i - b i * (2*avg b)) + (avg b)^2 := by ring
    unfold variance moment
    simp_rw [eq]
    rw [avg_add, avg_sub, avg_const, avg_mul]
    ring

theorem binary_variance (b : I → ℝ) (hb : ∀ i, binary (b i)) :
    variance b = spread (avg b) := by
  rw [variance_eq, moment, spread]
  simp_rw [square_eq (hb _)]
  ring

def cross (b : I → ℝ) := (size I * (avg b)^2 - moment b) / (size I - 1)

theorem real_diagonal (b : I → ℝ) (i : I) : product b i i = moment b :=
  uniform i (fun j => b j * b j)

theorem real_cross (b : I → ℝ) (hk : 1 < size I) (i j : I) (hne : i ≠ j) :
    product b i j = cross b := by
  classical
  have e : (∑ l, product b i l) = size I * product b i j + (moment b - product b i j) := by
    calc
      _ = ∑ l, (product b i j + if l = i then moment b - product b i j else 0) := by
        apply sum_congr rfl
        intro l _
        by_cases hl : l = i
        · simp [hl, real_diagonal]
        · rw [if_neg hl, add_zero]
          exact same_product b i l j (Ne.symm hl) hne
      _ = _ := by simp [sum_add_distrib, size]
  rw [product_sum] at e
  rw [cross, eq_div_iff (sub_pos.mpr hk).ne']
  linarith only [e]

theorem weighted_cross (b w : I → ℝ) (hk : 1 < size I)
    (hw : ∑ i, w i = 1) (i : I) :
    ∑ j, w j * product b i j = cross b + w i * (moment b - cross b) := by
  classical
  calc
    _ = ∑ j, (w j * cross b + if j = i then w i * (moment b - cross b) else 0) := by
      apply sum_congr rfl
      intro j _
      by_cases h : j = i
      · simp [h, real_diagonal]
        ring
      · rw [if_neg h, add_zero, real_cross b hk i j (Ne.symm h)]
    _ = _ := by simp [sum_add_distrib, ← sum_mul, hw]

theorem real_second (b w : I → ℝ) (hk : 1 < size I)
    (hw : ∑ i, w i = 1) :
    avg (fun σ => (forecast b w σ)^2) =
      cross b + concentration w * (moment b - cross b) := by
  have expand (σ : Perm I) :
      (forecast b w σ)^2 =
      ∑ i, w i * (∑ j, w j * (b (σ i) * b (σ j))) := by
    unfold forecast
    rw [pow_two, sum_mul]
    apply sum_congr rfl
    intro i _
    rw [mul_sum, mul_sum]
    apply sum_congr rfl
    intro j _
    ring
  simp_rw [expand]
  rw [commute]
  calc
    _ = ∑ i, w i * (∑ j, w j * product b i j) := by
      apply sum_congr rfl
      intro i _
      rw [scale, commute]
      simp_rw [scale]
      rfl
    _ = ∑ i, (w i * cross b + (w i)^2 * (moment b - cross b)) := by
      apply sum_congr rfl
      intro i _
      rw [weighted_cross b w hk hw]
      ring
    _ = _ := by simp [sum_add_distrib, ← sum_mul, hw, concentration]

/-- Exact excess squared error over the uniform average, averaged over
    every bijection of the gains to the fixed slots. -/
theorem real_excess (b w : I → ℝ) (hk : 1 < size I)
    (hw : ∑ i, w i = 1) (y : ℝ) :
    avg (fun σ => loss y (forecast b w σ)) - loss y (avg b) =
      variance b * (size I * concentration w - 1) / (size I - 1) := by
  letI : Nonempty (Perm I) := ⟨Equiv.refl I⟩
  have expand (σ : Perm I) :
      loss y (forecast b w σ) = ((forecast b w σ)^2 - forecast b w σ * (2*y)) + y^2 := by
    unfold loss
    ring
  simp_rw [expand]
  rw [avg_add, avg_sub, avg_const, avg_mul, mean_forecast b w hw, real_second b w hk hw,
    variance_eq]
  have h := sub_pos.mpr hk
  unfold cross loss
  field_simp
  ring

theorem real_optimum (b w : I → ℝ) (hk : 1 < size I)
    (hw : ∑ i, w i = 1) (y : ℝ) :
    loss y (avg b) ≤ avg (fun σ => loss y (forecast b w σ)) := by
  rw [← sub_nonneg, real_excess b w hk hw, dispersion w hk hw]
  have hv : 0 ≤ variance b := avg_nonneg fun _ => sq_nonneg _
  have hm : 0 < size I := by linarith
  exact div_nonneg
    (mul_nonneg hv (mul_nonneg hm.le (sum_nonneg fun _ _ => sq_nonneg _)))
    (sub_nonneg.mpr hk.le)

theorem assignment_test (b w : I → ℝ) (hk : 1 < size I)
    (hw : ∑ i, w i = 1) (y : ℝ) (π : Perm I) :
    loss y (forecast b w π) < loss y (avg b) ↔
    variance b * (size I * concentration w - 1) / (size I - 1) <
      avg (fun σ => loss y (forecast b w σ)) - loss y (forecast b w π) := by
  rw [← real_excess b w hk hw y, sub_lt_sub_iff_left]

theorem step_gain (y u p a : ℝ) :
    loss y u - loss y (u + a * (p-u)) = 2*a*(p-u)*(y-u) - a^2*(p-u)^2 := by
  unfold loss
  ring

/-- Binary specialization. The labels need not be independent. -/
theorem loss_excess (b w : I → ℝ) (hb : ∀ i, binary (b i)) (hk : 1 < size I)
    (hw : ∑ i, w i = 1) (y : ℝ) :
    avg (fun σ => loss y (forecast b w σ)) - loss y (avg b) =
      spread (avg b) * (size I * concentration w - 1) / (size I - 1) := by
  rw [real_excess b w hk hw, binary_variance b hb]

theorem strict_penalty (b w : I → ℝ) (hb : ∀ i, binary (b i)) (hk : 1 < size I)
    (hw : ∑ i, w i = 1) (y : ℝ) (hu : 0 < avg b) (hv : avg b < 1)
    (i : I) (hi : w i ≠ uniformWeights I i) :
    loss y (avg b) < avg (fun σ => loss y (forecast b w σ)) := by
  rw [← sub_pos, loss_excess b w hb hk hw, dispersion w hk hw]
  have hm : 0 < size I := by linarith
  exact div_pos
    (mul_pos (mul_pos hu (sub_pos.mpr hv))
      (mul_pos hm (sum_pos' (fun _ _ => sq_nonneg _)
        ⟨i, mem_univ _, sq_pos_of_ne_zero (sub_ne_zero.mpr hi)⟩))) (sub_pos.mpr hk)

end Donor

#print axioms Donor.variance_eq
#print axioms Donor.binary_variance
#print axioms Donor.real_diagonal
#print axioms Donor.real_cross
#print axioms Donor.weighted_cross
#print axioms Donor.real_second
#print axioms Donor.real_excess
#print axioms Donor.real_optimum
#print axioms Donor.assignment_test
#print axioms Donor.step_gain
#print axioms Donor.loss_excess
#print axioms Donor.strict_penalty
