import Witness

noncomputable section
namespace SetMass
open Finset Gain
variable {V I J : Type} [Fintype V] [DecidableEq V] [Fintype I] [Fintype J]

def normalizer (z d : ℝ) := 1 - prob z + prob z * Real.exp d

theorem normalizer_ratio (z d : ℝ) :
    normalizer z d = (1 + Real.exp (z+d)) / (1 + Real.exp z) := by
  have h : 0 < 1 + Real.exp z := add_pos zero_lt_one (Real.exp_pos _)
  unfold normalizer prob
  rw [Real.exp_add]
  field_simp
  ring

theorem soft_change (z d : ℝ) : soft (z+d) - soft z = Real.log (normalizer z d) := by
  unfold soft
  rw [normalizer_ratio, Real.log_div (add_pos zero_lt_one (Real.exp_pos _)).ne'
    (add_pos zero_lt_one (Real.exp_pos _)).ne']

theorem exponentiate (r : Row V) (i : V) (d : ℝ) :
    edit r d i = r.p i * (if i ∈ r.s then Real.exp d else 1) / normalizer r.z d := by
  have h : 0 < 1 + Real.exp r.z := add_pos zero_lt_one (Real.exp_pos _)
  have k : 0 < 1 + Real.exp (r.z+d) := add_pos zero_lt_one (Real.exp_pos _)
  have he := Real.exp_pos r.z
  rw [normalizer_ratio]
  by_cases hi : i ∈ r.s
  · simp only [edit, within, side, hi, if_true, prob]
    field_simp
    rw [Real.exp_add]
    ring
  · have hc : ∀ z, 1 - prob z = 1 / (1 + Real.exp z) := by
      intro z
      have h' : 0 < 1 + Real.exp z := add_pos zero_lt_one (Real.exp_pos _)
      unfold prob
      field_simp
      ring
    simp only [edit, within, side, hi, if_false, hc]
    field_simp

theorem score (r : Row V) (d : ℝ) :
    -Real.log (r.p r.y) - -Real.log (edit r d r.y) =
      label r * d - Real.log (normalizer r.z d) := by
  rw [token_saving, ce_formula, ce_formula, ← soft_change]
  ring

/-- These two controls allow arbitrary kernels and repeated values. -/
theorem histogram (e : I → ℝ) (π : Equiv.Perm I) (f : ℝ → ℝ) :
    ∑ i, f (e (π i)) = ∑ i, f (e i) :=
  Equiv.sum_comp π (fun i => f (e i))

theorem pair_potential (e : I → ℝ) (π : Equiv.Perm I) (k : ℝ → ℝ → ℝ) :
    ∑ i, ∑ j, k (e (π i)) (e (π j)) = ∑ i, ∑ j, k (e i) (e j) := by
  calc
    _ = ∑ i, ∑ j, k (e (π i)) (e j) := by
      apply sum_congr rfl
      intro i _
      exact histogram e π (k (e (π i)))
    _ = _ := histogram e π (fun a => ∑ j, k a (e j))

def direction (x : J → I → ℝ) (e : I → ℝ) (j : J) := ∑ i, x j i * e i
def relevance (r : J → Row V) (w : J → ℝ) (x : J → I → ℝ) (i : I) :=
  ∑ j, w j * (hits r j - prob (logits r j)) * x j i

theorem directional_identity (r : J → Row V) (w : J → ℝ) (x : J → I → ℝ) (e : I → ℝ) :
    moment w (hits r) (logits r) (direction x e) = ∑ i, relevance r w x i * e i := by
  exact linear_moment r w x e

theorem donor_criterion (r : J → Row V) (w : J → ℝ) (hw : ∀ j, 0 ≤ w j)
    (x : J → I → ℝ) (e : I → ℝ) :
    (∃ t, 0 < t ∧ 0 < categorical r w (direction x e) t) ↔
    0 < ∑ i, relevance r w x i * e i := by
  rw [positive_iff _ _ _ hw, directional_identity]

/-- Coordinate-wise clipping has a nonnegative scalar representation. -/
def cap (a : ℝ) := max (-2) (min 2 a)
def shrink (a : ℝ) := if a = 0 then 1 else cap a / a

theorem factor (a : ℝ) : 0 < shrink a ∧ shrink a ≤ 1 ∧ shrink a * a = cap a := by
  rcases lt_trichotomy a 0 with h|h|h
  · rw [shrink, if_neg h.ne]
    have hn : cap a < 0 := max_lt (by norm_num) (min_lt_of_right_lt h)
    have hc : a ≤ cap a := le_max_of_le_right (le_min (by linarith) (le_refl _))
    exact ⟨div_pos_of_neg_of_neg hn h, (div_le_iff_of_neg h).mpr (by simpa),
      div_mul_cancel₀ _ h.ne⟩
  · rw [h]
    norm_num [shrink,cap]
  · rw [shrink, if_neg h.ne']
    have hp : 0 < cap a := lt_max_of_lt_right (lt_min (by norm_num) h)
    have hc : cap a ≤ a := max_le (by linarith) (min_le_right _ _)
    exact ⟨div_pos hp h, (div_le_iff₀ h).mpr (by simpa), div_mul_cancel₀ _ h.ne'⟩

def effective (x : J → I → ℝ) (e : I → ℝ) (j : J) (i : I) :=
  shrink (direction x e j) * x j i

omit [Fintype J] in
theorem clipped (x : J → I → ℝ) (e : I → ℝ) :
    (fun j => cap (direction x e j)) = direction (effective x e) e := by
  funext j
  rw [← (factor (direction x e j)).2.2]
  simp only [direction,effective,mul_sum,mul_assoc]

theorem capped_criterion (r : J → Row V) (w : J → ℝ) (hw : ∀ j, 0 ≤ w j)
    (x : J → I → ℝ) (e : I → ℝ) :
    (∃ t, 0 < t ∧ 0 < categorical r w (fun j => cap (direction x e j)) t) ↔
    0 < ∑ i, relevance r w (effective x e) i * e i := by
  rw [clipped, donor_criterion _ _ hw]
theorem nonpositive_cost (r : J → Row V) (w h : J → ℝ) (hw : ∀ j, 0 ≤ w j)
    (hb : 0 < power w h) (hm : moment w (hits r) (logits r) h ≤ 0)
    {t : ℝ} (ht : 0 < t) : categorical r w h t < 0 := by
  rw [reduction]
  exact wrong_sign _ _ _ _ _ hw hb ht.ne' (mul_nonpos_of_nonneg_of_nonpos ht.le hm)

theorem fixed_improvement (r : J → Row V) (w h : J → ℝ) (hw : ∀ j, 0 ≤ w j)
    {t : ℝ} (ht : 0 < t) (hm : t * power w h / 8 < moment w (hits r) (logits r) h) :
    0 < categorical r w h t := by
  apply lt_of_lt_of_le _ (bound _ _ _ hw t).1
  linarith [mul_lt_mul_of_pos_left hm ht]

#print axioms nonpositive_cost
#print axioms fixed_improvement
#print axioms normalizer_ratio
#print axioms soft_change
#print axioms exponentiate
#print axioms score
#print axioms histogram
#print axioms pair_potential
#print axioms directional_identity
#print axioms donor_criterion
#print axioms factor
#print axioms clipped
#print axioms capped_criterion
end SetMass
