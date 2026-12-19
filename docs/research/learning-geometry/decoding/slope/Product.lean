import Parity

noncomputable section
namespace Broad

/-- None denotes the new product coordinate. The two old coordinates remain frozen. -/
def augmented (x : Bool × Bool) : Option Bool → ℝ
  | none => bits x true * bits x false
  | some f => bits x f

theorem appended_moment :
    moment (quarter * parity) augmented none = 1 / 4 := by
  change mixed (quarter * parity) bits true false = 1 / 4
  rw [interaction]
  rfl

theorem original_moment (f : Bool) : moment (quarter * parity) augmented (some f) = 0 :=
  hidden f

theorem appended_slope : deriv (logScore quarter parity augmented) 0 = 1 / 8 := by
  have hw : mass quarter ≠ 0 := by rw [unit_mass]; exact one_ne_zero
  rw [(log_slope _ _ _ balanced hw).deriv]
  norm_num [unit_mass, energy, Fintype.sum_option, original_moment, appended_moment]

variable {X F : Type} [Fintype X] [Fintype F]

theorem curvature_nonnegative (v : X → ℝ) (φ : X → F → ℝ) : 0 ≤ curvature v φ := by
  exact add_nonneg (mul_nonneg (by norm_num) (sq_nonneg _))
    (mul_nonneg (by norm_num) (Finset.sum_nonneg fun _ _ =>
      Finset.sum_nonneg fun _ _ => sq_nonneg _))

theorem positive_first_iff (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) (hw : mass w ≠ 0) :
    0 < deriv (logScore w m φ) 0 ↔ ∃ f, moment (w * m) φ f ≠ 0 := by
  rw [lt_iff_le_and_ne, and_iff_right (slope_nonnegative w m φ hc hw), ne_comm, ne_eq,
    slope_zero_iff w m φ hc hw, not_forall]

theorem positive_second_iff (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) (hw : mass w ≠ 0)
    (hm : ∀ f, moment (w * m) φ f = 0) :
    0 < deriv (deriv (logScore w m φ)) 0 ↔ ∃ f g, mixed (w * m) φ f g ≠ 0 := by
  have hs : 0 ≤ deriv (deriv (logScore w m φ)) 0 := by
    rw [(log_curvature w m φ hc hw hm).deriv]
    exact div_nonneg (curvature_nonnegative _ _) (sq_nonneg _)
  rw [lt_iff_le_and_ne, and_iff_right hs, ne_comm, ne_eq, second_zero_iff w m φ hc hw hm]
  simp only [not_forall, ne_eq]

#print axioms appended_moment
#print axioms original_moment
#print axioms appended_slope
#print axioms curvature_nonnegative
#print axioms positive_first_iff
#print axioms positive_second_iff

end Broad
