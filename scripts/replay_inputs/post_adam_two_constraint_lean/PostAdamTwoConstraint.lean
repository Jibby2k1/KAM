import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Closest correction of a proposed displacement under two constraints

The proposal may come from any source. The constraints are two specified
first-order margins, with unit real gradient normals. No optimizer
recurrence or learning claim is needed for the geometric conclusions.
-/

namespace KAM.PostAdamTwoConstraint

open scoped InnerProductSpace
noncomputable section

def feasibleStock (a b : ℝ) : Prop := a ≤ 0 ∧ b ≤ 0

def firstOnly (ρ a b : ℝ) : Prop := 0 < a ∧ b - ρ*a ≤ 0

def secondOnly (ρ a b : ℝ) : Prop := 0 < b ∧ a - ρ*b ≤ 0

def multipliers (ρ a b : ℝ) : ℝ × ℝ := by
  classical
  exact if feasibleStock a b then (0,0)
    else if firstOnly ρ a b then (a,0)
    else if secondOnly ρ a b then (0,b)
    else ((a-ρ*b)/(1-ρ^2),(b-ρ*a)/(1-ρ^2))

def firstResidual (ρ a lam η : ℝ) : ℝ := a - lam - ρ*η

def secondResidual (ρ b lam η : ℝ) : ℝ := b - ρ*lam - η

structure Certificate (ρ a b lam η : ℝ) : Prop where
  first_nonneg : 0 ≤ lam
  second_nonneg : 0 ≤ η
  first_feasible : firstResidual ρ a lam η ≤ 0
  second_feasible : secondResidual ρ b lam η ≤ 0
  first_complement : lam * firstResidual ρ a lam η = 0
  second_complement : η * secondResidual ρ b lam η = 0

theorem gram_determinant_positive (ρ : ℝ) (lo : -1 < ρ) (hi : ρ < 1) :
    0 < 1-ρ^2 := by
  nlinarith [mul_pos (sub_pos.mpr hi) (show 0 < 1+ρ by linarith)]

theorem stock_branch (ρ a b : ℝ) (stock : feasibleStock a b) :
    multipliers ρ a b = (0,0) := by
  classical
  simp only [multipliers,if_pos stock]

theorem first_branch (ρ a b : ℝ) (one : firstOnly ρ a b) :
    multipliers ρ a b = (a,0) := by
  classical
  have notStock : ¬ feasibleStock a b := fun st => (not_lt_of_ge st.1) one.1
  simp only [multipliers,if_neg notStock,if_pos one]

theorem second_branch (ρ a b : ℝ) (notFirst : ¬ firstOnly ρ a b)
    (one : secondOnly ρ a b) :
    multipliers ρ a b = (0,b) := by
  classical
  have notStock : ¬ feasibleStock a b := fun st => (not_lt_of_ge st.2) one.1
  simp only [multipliers,if_neg notStock,if_neg notFirst,if_pos one]

theorem two_active_branch (ρ a b : ℝ) (notStock : ¬ feasibleStock a b)
    (notFirst : ¬ firstOnly ρ a b) (notSecond : ¬ secondOnly ρ a b) :
    multipliers ρ a b = ((a-ρ*b)/(1-ρ^2),(b-ρ*a)/(1-ρ^2)) := by
  classical
  simp only [multipliers,if_neg notStock,if_neg notFirst,if_neg notSecond]

/-- The two single-active branches cannot overlap for a positive determinant. -/
theorem single_active_cases_disjoint (ρ a b : ℝ) (lo : -1 < ρ) (hi : ρ < 1)
    (first : firstOnly ρ a b) : ¬ secondOnly ρ a b := by
  intro second
  have ha := first.1
  have hb := second.1
  have B : b ≤ ρ*a := by linarith [first.2]
  have A : a ≤ ρ*b := by linarith [second.2]
  have rho : 0 ≤ ρ := by
    by_contra! neg
    have bad := mul_neg_of_neg_of_pos neg ha
    linarith
  have mult := mul_le_mul_of_nonneg_left B rho
  have positive := mul_pos (gram_determinant_positive ρ lo hi) ha
  nlinarith

private theorem remaining_numerators_if_first_positive (ρ a b : ℝ)
    (det : 0 < 1-ρ^2) (positive : 0 < a)
    (notFirst : ¬ firstOnly ρ a b) (notSecond : ¬ secondOnly ρ a b) :
    0 < a-ρ*b ∧ 0 < b-ρ*a := by
  have B : 0 < b-ρ*a :=
    lt_of_not_ge fun bad => notFirst ⟨positive,bad⟩
  refine ⟨?_,B⟩
  by_cases hb : 0 < b
  · exact lt_of_not_ge fun bad => notSecond ⟨hb,bad⟩
  · have bound : ρ*a < b := by linarith
    have neg : ρ < 0 := by
      by_contra! nonneg
      have prod : 0 ≤ ρ*a := mul_nonneg nonneg positive.le
      linarith
    have rev := mul_lt_mul_of_neg_left bound neg
    have gap := mul_pos det positive
    nlinarith

theorem remaining_strictly_positive_numerators (ρ a b : ℝ)
    (lo : -1 < ρ) (hi : ρ < 1) (notStock : ¬ feasibleStock a b)
    (notFirst : ¬ firstOnly ρ a b) (notSecond : ¬ secondOnly ρ a b) :
    0 < a-ρ*b ∧ 0 < b-ρ*a := by
  have det := gram_determinant_positive ρ lo hi
  by_cases ha : 0 < a
  · exact remaining_numerators_if_first_positive ρ a b det ha notFirst notSecond
  · have hb : 0 < b := lt_of_not_ge fun h => notStock ⟨le_of_not_gt ha,h⟩
    exact (remaining_numerators_if_first_positive ρ b a det hb notSecond notFirst).symm

theorem both_binding_residuals (ρ a b : ℝ) (lo : -1 < ρ) (hi : ρ < 1) :
    firstResidual ρ a ((a-ρ*b)/(1-ρ^2)) ((b-ρ*a)/(1-ρ^2)) = 0 ∧
    secondResidual ρ b ((a-ρ*b)/(1-ρ^2)) ((b-ρ*a)/(1-ρ^2)) = 0 := by
  have den := (gram_determinant_positive ρ lo hi).ne'
  constructor
  · unfold firstResidual
    field_simp
    ring
  · unfold secondResidual
    field_simp
    ring

/-- All four cases satisfy primal feasibility, nonnegativity, and
complementarity in the scalar Gram coordinates. -/
theorem selected_multipliers_certified (ρ a b : ℝ) (lo : -1 < ρ) (hi : ρ < 1) :
    Certificate ρ a b (multipliers ρ a b).1 (multipliers ρ a b).2 := by
  by_cases stock : feasibleStock a b
  · rw [stock_branch ρ a b stock]
    exact ⟨le_rfl,le_rfl,by simpa [firstResidual] using stock.1,
      by simpa [secondResidual] using stock.2,by simp,by simp⟩
  · by_cases one : firstOnly ρ a b
    · rw [first_branch ρ a b one]
      exact ⟨one.1.le,le_rfl,by simp [firstResidual],by simpa [secondResidual] using one.2,
        by simp [firstResidual],by simp⟩
    · by_cases two : secondOnly ρ a b
      · rw [second_branch ρ a b one two]
        exact ⟨le_rfl,two.1.le,by simpa [firstResidual] using two.2,by simp [secondResidual],
          by simp,by simp [secondResidual]⟩
      · rw [two_active_branch ρ a b stock one two]
        have hp := remaining_strictly_positive_numerators ρ a b lo hi stock one two
        have det := gram_determinant_positive ρ lo hi
        have zeros := both_binding_residuals ρ a b lo hi
        exact ⟨(div_pos hp.1 det).le,(div_pos hp.2 det).le,zeros.1.le,zeros.2.le,
          by rw [zeros.1,mul_zero],by rw [zeros.2,mul_zero]⟩

theorem gram_homogeneous_trivial (ρ u v : ℝ) (lo : -1 < ρ) (hi : ρ < 1)
    (first : u+ρ*v=0) (second : ρ*u+v=0) : u=0 ∧ v=0 := by
  have core : (1-ρ^2)*u=0 := by
    calc
      _ = (u+ρ*v)-ρ*(ρ*u+v) := by ring
      _ = 0 := by rw [first,second,mul_zero,sub_self]
  have hu := (mul_eq_zero.mp core).resolve_left (gram_determinant_positive ρ lo hi).ne'
  exact ⟨hu,by simpa [hu] using second⟩

section Geometry

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def admissible (g h : E) (μ ν : ℝ) (step : E) : Prop :=
  ⟪g,step⟫_ℝ + μ ≤ 0 ∧ ⟪h,step⟫_ℝ + ν ≤ 0

def corrected (g h proposal : E) (lam η : ℝ) : E :=
  proposal - lam • g - η • h

def proposalMultipliers (g h proposal : E) (μ ν : ℝ) : ℝ × ℝ :=
  multipliers ⟪g,h⟫_ℝ (⟪g,proposal⟫_ℝ+μ) (⟪h,proposal⟫_ℝ+ν)

def projected (g h proposal : E) (μ ν : ℝ) : E :=
  let m := proposalMultipliers g h proposal μ ν
  corrected g h proposal m.1 m.2

theorem unit_normals_linearly_independent (g h : E)
    (ug : ‖g‖=1) (uh : ‖h‖=1) (lo : -1 < ⟪g,h⟫_ℝ) (hi : ⟪g,h⟫_ℝ < 1)
    (u v : ℝ) (zero : u • g + v • h = 0) :
    u=0 ∧ v=0 := by
  have left := congrArg (fun z : E => ⟪g,z⟫_ℝ) zero
  have right := congrArg (fun z : E => ⟪h,z⟫_ℝ) zero
  simp only [inner_add_right,real_inner_smul_right,real_inner_self_eq_norm_sq,
    ug,uh,one_pow,mul_one,inner_zero_right] at left right
  rw [real_inner_comm g h] at right
  apply gram_homogeneous_trivial ⟪g,h⟫_ℝ u v lo hi <;> linarith

theorem corrected_first_margin (g h proposal : E) (μ lam η : ℝ) (unit : ‖g‖=1) :
    ⟪g,corrected g h proposal lam η⟫_ℝ+μ =
      firstResidual ⟪g,h⟫_ℝ (⟪g,proposal⟫_ℝ+μ) lam η := by
  simp only [corrected,inner_sub_right,real_inner_smul_right,real_inner_self_eq_norm_sq,
    unit,one_pow,mul_one,firstResidual]
  ring

theorem corrected_second_margin (g h proposal : E) (ν lam η : ℝ) (unit : ‖h‖=1) :
    ⟪h,corrected g h proposal lam η⟫_ℝ+ν =
      secondResidual ⟪g,h⟫_ℝ (⟪h,proposal⟫_ℝ+ν) lam η := by
  simp only [corrected,inner_sub_right,real_inner_smul_right,real_inner_self_eq_norm_sq,
    unit,one_pow,mul_one,secondResidual,real_inner_comm g h]
  ring

theorem projected_step_feasible (g h proposal : E) (μ ν : ℝ)
    (ug : ‖g‖=1) (uh : ‖h‖=1) (lo : -1 < ⟪g,h⟫_ℝ) (hi : ⟪g,h⟫_ℝ < 1) :
    admissible g h μ ν (projected g h proposal μ ν) := by
  have cert := selected_multipliers_certified ⟪g,h⟫_ℝ (⟪g,proposal⟫_ℝ+μ) (⟪h,proposal⟫_ℝ+ν) lo hi
  unfold admissible projected proposalMultipliers
  dsimp only
  rw [corrected_first_margin _ _ _ _ _ _ ug,corrected_second_margin _ _ _ _ _ _ uh]
  exact ⟨cert.first_feasible,cert.second_feasible⟩

/-- The exact excess has a squared-separation term and two signed slack
terms. Complementarity is required only at the proposed corrected point. -/
theorem exact_squared_excess_identity (g h proposal candidate : E) (μ ν lam η : ℝ)
    (first : lam * (⟪g,corrected g h proposal lam η⟫_ℝ+μ)=0)
    (second : η * (⟪h,corrected g h proposal lam η⟫_ℝ+ν)=0) :
    ‖candidate-proposal‖^2 - ‖corrected g h proposal lam η-proposal‖^2 =
      ‖candidate-corrected g h proposal lam η‖^2
        - 2*lam*(⟪g,candidate⟫_ℝ+μ) - 2*η*(⟪h,candidate⟫_ℝ+ν) := by
  let x := corrected g h proposal lam η
  change ‖candidate-proposal‖^2-‖x-proposal‖^2 =
    ‖candidate-x‖^2-2*lam*(⟪g,candidate⟫_ℝ+μ)-2*η*(⟪h,candidate⟫_ℝ+ν)
  have sum : candidate-proposal=(x-proposal)+(candidate-x) := by abel
  have shift : x-proposal = -(lam • g + η • h) := by
    dsimp only [x,corrected]
    abel
  have cross :
      ⟪x-proposal,candidate-x⟫_ℝ = -lam*(⟪g,candidate⟫_ℝ+μ)-η*(⟪h,candidate⟫_ℝ+ν) := by
    rw [shift,inner_neg_left,inner_add_left,real_inner_smul_left,real_inner_smul_left,
      inner_sub_right,inner_sub_right]
    change lam*(⟪g,x⟫_ℝ+μ)=0 at first
    change η*(⟪h,x⟫_ℝ+ν)=0 at second
    nlinarith
  rw [sum,norm_add_sq_real,cross]
  ring

/-- The feasible correction is a strong Euclidean projection of the original
proposal. Every feasible candidate pays at least its squared separation. -/
theorem projected_squared_excess (g h proposal candidate : E) (μ ν : ℝ)
    (ug : ‖g‖=1) (uh : ‖h‖=1) (lo : -1 < ⟪g,h⟫_ℝ) (hi : ⟪g,h⟫_ℝ < 1)
    (feasible : admissible g h μ ν candidate) :
    ‖candidate-proposal‖^2 - ‖projected g h proposal μ ν-proposal‖^2 ≥
      ‖candidate-projected g h proposal μ ν‖^2 := by
  let m := proposalMultipliers g h proposal μ ν
  have cert : Certificate ⟪g,h⟫_ℝ (⟪g,proposal⟫_ℝ+μ) (⟪h,proposal⟫_ℝ+ν) m.1 m.2 :=
    selected_multipliers_certified _ _ _ lo hi
  have first : m.1 * (⟪g,corrected g h proposal m.1 m.2⟫_ℝ+μ)=0 := by
    rw [corrected_first_margin _ _ _ _ _ _ ug]
    exact cert.first_complement
  have second : m.2 * (⟪h,corrected g h proposal m.1 m.2⟫_ℝ+ν)=0 := by
    rw [corrected_second_margin _ _ _ _ _ _ uh]
    exact cert.second_complement
  change ‖candidate-proposal‖^2-‖corrected g h proposal m.1 m.2-proposal‖^2 ≥
    ‖candidate-corrected g h proposal m.1 m.2‖^2
  rw [exact_squared_excess_identity g h proposal candidate μ ν m.1 m.2 first second]
  have ng := mul_nonpos_of_nonneg_of_nonpos cert.first_nonneg feasible.1
  have nh := mul_nonpos_of_nonneg_of_nonpos cert.second_nonneg feasible.2
  nlinarith

theorem projected_is_unique_nearest (g h proposal : E) (μ ν : ℝ)
    (ug : ‖g‖=1) (uh : ‖h‖=1) (lo : -1 < ⟪g,h⟫_ℝ) (hi : ⟪g,h⟫_ℝ < 1) :
    ∃! x : E, admissible g h μ ν x ∧
      ∀ y : E, admissible g h μ ν y → ‖x-proposal‖^2 ≤ ‖y-proposal‖^2 := by
  refine ⟨projected g h proposal μ ν,⟨projected_step_feasible g h proposal μ ν ug uh lo hi,?_⟩,?_⟩
  · intro y hy
    have excess := projected_squared_excess g h proposal y μ ν ug uh lo hi hy
    nlinarith [sq_nonneg ‖y - projected g h proposal μ ν‖]
  · intro y hy
    have reverse := hy.2 _ (projected_step_feasible g h proposal μ ν ug uh lo hi)
    have excess := projected_squared_excess g h proposal y μ ν ug uh lo hi hy.1
    have zero : ‖y - projected g h proposal μ ν‖=0 := by
      nlinarith [norm_nonneg (y-projected g h proposal μ ν)]
    exact sub_eq_zero.mp (norm_eq_zero.mp zero)



/-- The exact nearest correction is invariant to how the constraints are listed. -/
theorem projected_is_invariant_to_constraint_swap (g h proposal : E) (μ ν : ℝ)
    (ug : ‖g‖=1) (uh : ‖h‖=1) (lo : -1 < ⟪g,h⟫_ℝ) (hi : ⟪g,h⟫_ℝ < 1) :
    projected g h proposal μ ν = projected h g proposal ν μ := by
  let p := projected g h proposal μ ν
  let q := projected h g proposal ν μ
  have lo' : -1 < ⟪h,g⟫_ℝ := by simpa only [real_inner_comm g h] using lo
  have hi' : ⟪h,g⟫_ℝ < 1 := by simpa only [real_inner_comm g h] using hi
  have hp : admissible g h μ ν p := projected_step_feasible g h proposal μ ν ug uh lo hi
  have hq : admissible h g ν μ q := projected_step_feasible h g proposal ν μ uh ug lo' hi'
  have p' : admissible h g ν μ p := ⟨hp.2,hp.1⟩
  have q' : admissible g h μ ν q := ⟨hq.2,hq.1⟩
  have left := projected_squared_excess g h proposal q μ ν ug uh lo hi q'
  have right := projected_squared_excess h g proposal p ν μ uh ug lo' hi' p'
  change ‖q-proposal‖^2 - ‖p-proposal‖^2 ≥ ‖q-p‖^2 at left
  change ‖p-proposal‖^2 - ‖q-proposal‖^2 ≥ ‖p-q‖^2 at right
  have zero : ‖p-q‖=0 := by nlinarith [norm_nonneg (p-q),sq_nonneg ‖q-p‖]
  exact sub_eq_zero.mp (norm_eq_zero.mp zero)

/-- The sum of the requested margins yields a lower bound for every
feasible step, independently of the optimizer proposal. -/
theorem combined_margin_norm_bound (g h step : E) (μ ν : ℝ)
    (feasible : admissible g h μ ν step) :
    μ+ν ≤ ‖g+h‖ * ‖step‖ := by
  have sum : ⟪g+h,step⟫_ℝ+μ+ν ≤ 0 := by
    rw [inner_add_left]
    linarith [feasible.1,feasible.2]
  linarith [neg_le_abs ⟪g+h,step⟫_ℝ,abs_real_inner_le_norm (g+h) step]

theorem near_opposition_forces_large_feasible_steps (g h step : E) (μ ν : ℝ)
    (ug : ‖g‖=1) (uh : ‖h‖=1) (lo : -1 < ⟪g,h⟫_ℝ)
    (feasible : admissible g h μ ν step) :
    (μ+ν)/Real.sqrt (2+2*⟪g,h⟫_ℝ) ≤ ‖step‖ := by
  have radius : ‖g+h‖ = Real.sqrt (2+2*⟪g,h⟫_ℝ) := by
    rw [← Real.sqrt_sq (norm_nonneg (g+h)),norm_add_sq_real,ug,uh]
    congr 1
    ring
  have positive : 0 < Real.sqrt (2+2*⟪g,h⟫_ℝ) := Real.sqrt_pos.mpr (by linarith)
  have nd := combined_margin_norm_bound g h step μ ν feasible
  rw [radius,mul_comm] at nd
  exact (div_le_iff₀ positive).mpr nd

/-- Unit normals at correlation minus one are exactly opposed. -/
theorem correlation_minus_one_means_opposed (g h : E)
    (ug : ‖g‖=1) (uh : ‖h‖=1) (opposed : ⟪g,h⟫_ℝ = -1) :
    h = -g := by
  have square := norm_add_sq_real g h
  rw [ug,uh,opposed] at square
  have zero : ‖g+h‖=0 := by nlinarith [norm_nonneg (g+h)]
  have sum := norm_eq_zero.mp zero
  calc
    h = (g+h)-g := by abel
    _ = -g := by rw [sum,zero_sub]

/-- The opposed constraints define an interval in the common normal.
The interval is empty exactly when the sum of the margins is positive. -/
theorem opposed_feasible_iff (g : E) (μ ν : ℝ) (unit : ‖g‖=1) :
    (∃ step : E, admissible g (-g) μ ν step) ↔ μ+ν≤0 := by
  constructor
  · rintro ⟨x,hf⟩
    rcases hf with ⟨first,second⟩
    rw [inner_neg_left] at second
    linarith
  · intro total
    refine ⟨(-μ) • g, ?_⟩
    unfold admissible
    rw [inner_neg_left,real_inner_smul_right,real_inner_self_eq_norm_sq,unit,one_pow,mul_one]
    constructor <;> linarith

theorem opposed_positive_margins_infeasible (g h : E) (μ ν : ℝ)
    (ug : ‖g‖=1) (uh : ‖h‖=1) (opposed : ⟪g,h⟫_ℝ = -1) (total : 0 < μ+ν) :
    ¬ ∃ step : E, admissible g h μ ν step := by
  rw [correlation_minus_one_means_opposed g h ug uh opposed,opposed_feasible_iff g μ ν ug]
  exact not_le_of_gt total

/-- The squared correction size can be computed from the two scalars
and the original correlations, without building the vector again. -/
theorem correction_norm_gram (g h proposal : E) (lam η : ℝ)
    (ug : ‖g‖=1) (uh : ‖h‖=1) :
    ‖proposal - corrected g h proposal lam η‖^2 = lam^2+2*lam*η*⟪g,h⟫_ℝ+η^2 := by
  have shift : proposal - corrected g h proposal lam η = lam • g + η • h := by
    unfold corrected
    abel
  rw [shift,norm_add_sq_real,norm_smul,norm_smul,real_inner_smul_left,real_inner_smul_right,
    ug,uh,mul_one,mul_one,Real.norm_eq_abs,Real.norm_eq_abs,sq_abs,sq_abs]
  ring

/-- A separately verified quadratic upper model and positive remaining
margins imply simultaneous finite-step loss decreases for the two tasks. -/
theorem finite_step_declines_under_quadratic_models (g h base step : E) (μ ν : ℝ)
    (loss1 loss2 : E → ℝ) (scale1 scale2 L1 L2 : ℝ)
    (feasible : admissible g h μ ν step) (s1 : 0≤scale1) (s2 : 0≤scale2)
    (upper1 : loss1 (base+step) ≤ loss1 base + scale1*⟪g,step⟫_ℝ + L1/2*‖step‖^2)
    (upper2 : loss2 (base+step) ≤ loss2 base + scale2*⟪h,step⟫_ℝ + L2/2*‖step‖^2)
    (budget1 : L1/2*‖step‖^2 < scale1*μ) (budget2 : L2/2*‖step‖^2 < scale2*ν) :
    loss1 (base+step) < loss1 base ∧ loss2 (base+step) < loss2 base := by
  have first := mul_le_mul_of_nonneg_left feasible.1 s1
  have second := mul_le_mul_of_nonneg_left feasible.2 s2
  exact ⟨by nlinarith,by nlinarith⟩

end Geometry

end

end KAM.PostAdamTwoConstraint
