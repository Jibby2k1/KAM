import Density

noncomputable section
namespace Votes

/-- z is the log probability of the observed token, after the model's own normalization. -/
def assigned (a v z : ℝ) := (1 - a) * Real.exp z + a * v
def trainingLoss (a v z : ℝ) := -Real.log (assigned a v z)
def responsibility (a v z : ℝ) := (1 - a) * Real.exp z / assigned a v z

theorem assigned_pos {a v : ℝ} (ha : 0 ≤ a) (hu : a < 1) (hv : 0 ≤ v) (z : ℝ) :
    0 < assigned a v z :=
  add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr hu) (Real.exp_pos _)) (mul_nonneg ha hv)

theorem assigned_derivative (a v z : ℝ) :
    HasDerivAt (assigned a v) ((1 - a) * Real.exp z) z :=
  ((Real.hasDerivAt_exp z).const_mul (1 - a)).add_const (a * v)

theorem training_derivative {a v : ℝ} (ha : 0 ≤ a) (hu : a < 1) (hv : 0 ≤ v) (z : ℝ) :
    HasDerivAt (trainingLoss a v) (-(responsibility a v z)) z :=
  ((assigned_derivative a v z).log (assigned_pos ha hu hv z).ne').neg

theorem frozen_vote_chain {a v : ℝ} (ha : 0 ≤ a) (hu : a < 1) (hv : 0 ≤ v)
    {f : ℝ → ℝ} {z t : ℝ} (hf : HasDerivAt f z t) :
    HasDerivAt (fun s => trainingLoss a v (f s)) (-(responsibility a v (f t)) * z) t :=
  (training_derivative ha hu hv (f t)).comp t hf

theorem miss {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) (z : ℝ) :
    responsibility a 0 z = 1 ∧
    trainingLoss a 0 z = -z - Real.log (1 - a) ∧
    HasDerivAt (trainingLoss a 0) (-1) z := by
  have hs := sub_pos.mpr hu
  have hr : responsibility a 0 z = 1 := by
    rw [responsibility, assigned, mul_zero, add_zero,
      div_self (mul_pos hs (Real.exp_pos z)).ne']
  refine ⟨hr, ?_, ?_⟩
  · rw [trainingLoss, assigned, mul_zero, add_zero, Real.log_mul hs.ne' (Real.exp_pos z).ne',
      Real.log_exp]
    ring
  · rw [← hr]
    exact training_derivative ha hu (le_refl _) z

theorem hit {a v : ℝ} (ha : 0 < a) (hu : a < 1) (hv : 0 < v) (z : ℝ) :
    0 < responsibility a v z ∧ responsibility a v z < 1 := by
  have hd := assigned_pos ha.le hu hv.le z
  exact ⟨div_pos (mul_pos (sub_pos.mpr hu) (Real.exp_pos _)) hd,
    (div_lt_one hd).mpr (lt_add_of_pos_right _ (mul_pos ha hv))⟩

theorem hit_gradient {a v : ℝ} (ha : 0 < a) (hu : a < 1) (hv : 0 < v) (z : ℝ) :
    -1 < deriv (trainingLoss a v) z ∧ deriv (trainingLoss a v) z < 0 := by
  rw [(training_derivative ha.le hu hv.le z).deriv]
  obtain ⟨hl, hh⟩ := hit ha hu hv z
  constructor <;> linarith

theorem responsibility_derivative {a v : ℝ} (ha : 0 ≤ a) (hu : a < 1) (hv : 0 ≤ v) (z : ℝ) :
    HasDerivAt (responsibility a v)
      (responsibility a v z * (1 - responsibility a v z)) z := by
  have hd := assigned_pos ha hu hv z
  have h := ((Real.hasDerivAt_exp z).const_mul (1 - a)).fun_div
    (assigned_derivative a v z) hd.ne'
  convert h using 1
  unfold responsibility
  field_simp

theorem hit_weight_increases {a v : ℝ} (ha : 0 < a) (hu : a < 1) (hv : 0 < v) (z : ℝ) :
    0 < deriv (responsibility a v) z := by
  rw [(responsibility_derivative ha.le hu hv.le z).deriv]
  obtain ⟨hl, hh⟩ := hit ha hu hv z
  exact mul_pos hl (sub_pos.mpr hh)

theorem under_half {a v : ℝ} (ha : 0 ≤ a) (hu : a < 1) (hv : 0 ≤ v) (z : ℝ) :
    responsibility a v z < 1 / 2 ↔ (1 - a) * Real.exp z < a * v := by
  rw [responsibility, div_lt_iff₀ (assigned_pos ha hu hv z), assigned]
  constructor <;> intro h <;> linarith

theorem observed_token {I : Type} [Fintype I] (p : Base I) (v : Law I) (a : ℝ) (i : I) :
    trainingLoss a (v.v i) (Real.log (p.p i)) = -Real.log (mix p v a i) := by
  rw [trainingLoss, assigned, Real.exp_log (p.pos i), mix]

#print axioms assigned_pos
#print axioms assigned_derivative
#print axioms training_derivative
#print axioms frozen_vote_chain
#print axioms miss
#print axioms hit
#print axioms hit_gradient
#print axioms responsibility_derivative
#print axioms hit_weight_increases
#print axioms under_half
#print axioms observed_token

end Votes
