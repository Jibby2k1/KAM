import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.ObservationWriteRisk

open scoped RealInnerProductSpace

variable {W O F V : Type*}
variable [NormedAddCommGroup V] [InnerProductSpace ℝ V]

noncomputable def cellMass (s : Finset W) (p : W → ℝ) : ℝ :=
  ∑ i ∈ s, p i

noncomputable def cellMean (s : Finset W) (p : W → ℝ) (target : W → V) : V :=
  (cellMass s p)⁻¹ • (∑ i ∈ s, p i • target i)

noncomputable def cellLoss (s : Finset W) (p : W → ℝ) (target : W → V) (guess : V) : ℝ :=
  ∑ i ∈ s, p i*‖target i-guess‖^2

private theorem residual_mean_zero (s : Finset W) (p : W → ℝ) (target : W → V)
    (hp : ∀ i ∈ s, 0 ≤ p i) :
    (∑ i ∈ s, p i • (target i-cellMean s p target)) = 0 := by
  simp only [smul_sub,Finset.sum_sub_distrib,← Finset.sum_smul]
  change (∑ i ∈ s, p i • target i)-cellMass s p • cellMean s p target = 0
  by_cases hm : cellMass s p = 0
  · have zeroP := (Finset.sum_eq_zero_iff_of_nonneg hp).mp hm
    have zeroV : (∑ i ∈ s, p i • target i) = 0 :=
      Finset.sum_eq_zero fun i hi => by rw [zeroP i hi,zero_smul]
    rw [zeroV,hm,zero_smul,sub_zero]
  · rw [cellMean,smul_smul,mul_inv_cancel₀ hm,one_smul,sub_self]

/-- Squared loss on one finite observation fiber splits into intrinsic risk and guess error. -/
theorem finite_cell_loss_decomposition (s : Finset W) (p : W → ℝ) (target : W → V)
    (hp : ∀ i ∈ s, 0 ≤ p i) (guess : V) :
    cellLoss s p target guess =
      cellLoss s p target (cellMean s p target)+cellMass s p*‖cellMean s p target-guess‖^2 := by
  let m := cellMean s p target
  have expand (i : W) : p i*‖target i-guess‖^2 =
      p i*‖target i-m‖^2 + 2*(p i*inner ℝ (target i-m) (m-guess)) + p i*‖m-guess‖^2 := by
    rw [show target i-guess = (target i-m)+(m-guess) by abel,norm_add_sq_real]
    ring
  have cross : (∑ i ∈ s, p i*inner ℝ (target i-m) (m-guess)) = 0 := by
    simp_rw [← real_inner_smul_left]
    rw [← sum_inner]
    change inner ℝ (∑ i ∈ s, p i • (target i-cellMean s p target)) (m-guess) = 0
    rw [residual_mean_zero s p target hp]
    simp
  unfold cellLoss
  simp_rw [expand]
  simp only [Finset.sum_add_distrib,← Finset.mul_sum,← Finset.sum_mul,cross,mul_zero,add_zero]
  rfl

theorem finite_cell_mean_minimizes (s : Finset W) (p : W → ℝ) (target : W → V)
    (hp : ∀ i ∈ s, 0 ≤ p i) (guess : V) :
    cellLoss s p target (cellMean s p target) ≤ cellLoss s p target guess := by
  rw [finite_cell_loss_decomposition s p target hp guess]
  exact le_add_of_nonneg_right (mul_nonneg (Finset.sum_nonneg hp) (sq_nonneg _))

theorem finite_positive_cell_mean_unique (s : Finset W) (p : W → ℝ) (target : W → V)
    (hp : ∀ i ∈ s, 0 ≤ p i) (positive : 0 < cellMass s p) (guess : V) :
    cellLoss s p target guess = cellLoss s p target (cellMean s p target) ↔
      guess = cellMean s p target := by
  constructor
  · intro h
    rw [finite_cell_loss_decomposition s p target hp guess,add_eq_left] at h
    have hs := (mul_eq_zero.mp h).resolve_left positive.ne'
    have zeroNorm : ‖cellMean s p target-guess‖ = 0 := by nlinarith only [hs]
    exact (sub_eq_zero.mp (norm_eq_zero.mp zeroNorm)).symm
  · rintro rfl
    rfl

variable [Fintype W]

def observationCell [DecidableEq O] (observe : W → O) (outcome : O) : Finset W :=
  Finset.univ.filter (fun i => observe i = outcome)

noncomputable def conditionalMean [DecidableEq O] (p : W → ℝ) (target : W → V)
    (observe : W → O) (outcome : O) : V :=
  cellMean (observationCell observe outcome) p target

noncomputable def squaredRisk (p : W → ℝ) (target prediction : W → V) : ℝ :=
  ∑ i, p i*‖target i-prediction i‖^2

variable [Fintype O] [DecidableEq O]

omit [InnerProductSpace ℝ V] in
private theorem risk_as_fibers (p : W → ℝ) (target : W → V) (observe : W → O)
    (rule : O → V) :
    squaredRisk p target (rule ∘ observe) =
      ∑ o, cellLoss (observationCell observe o) p target (rule o) := by
  unfold squaredRisk
  rw [← Finset.sum_fiberwise Finset.univ observe]
  apply Finset.sum_congr rfl
  intro o _
  unfold cellLoss observationCell
  apply Finset.sum_congr rfl
  intro i hi
  simp only [Function.comp_apply,(Finset.mem_filter.mp hi).2]

theorem observation_loss_decomposition (p : W → ℝ) (target : W → V) (hp : ∀ i, 0 ≤ p i)
    (observe : W → O) (rule : O → V) :
    squaredRisk p target (rule ∘ observe) =
      squaredRisk p target (conditionalMean p target observe ∘ observe) +
      squaredRisk p (conditionalMean p target observe ∘ observe) (rule ∘ observe) := by
  let m := conditionalMean p target observe
  have perCell (o : O) : cellLoss (observationCell observe o) p target (rule o) =
      cellLoss (observationCell observe o) p target (m o) +
        cellLoss (observationCell observe o) p (m ∘ observe) (rule o) := by
    rw [finite_cell_loss_decomposition _ p target (fun i _ => hp i)]
    have side : cellLoss (observationCell observe o) p (m ∘ observe) (rule o) =
        cellMass (observationCell observe o) p*‖m o-rule o‖^2 := by
      unfold cellLoss cellMass
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro i hi
      simp only [Function.comp_apply,(Finset.mem_filter.mp hi).2]
    rw [side]
    rfl
  rw [risk_as_fibers _ _ observe rule,risk_as_fibers _ _ observe (conditionalMean p target observe),
    risk_as_fibers _ _ observe rule,← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun o _ => perCell o

omit [Fintype O] [DecidableEq O] [InnerProductSpace ℝ V] in
theorem squared_risk_nonnegative (p : W → ℝ) (target prediction : W → V) (hp : ∀ i, 0 ≤ p i) :
    0 ≤ squaredRisk p target prediction :=
  Finset.sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)

omit [Fintype O] [DecidableEq O] [InnerProductSpace ℝ V] in
theorem squared_risk_zero_iff (p : W → ℝ) (target prediction : W → V) (hp : ∀ i, 0 ≤ p i) :
    squaredRisk p target prediction = 0 ↔ ∀ i, 0 < p i → target i = prediction i := by
  unfold squaredRisk
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun i _ => mul_nonneg (hp i) (sq_nonneg _))]
  constructor
  · intro all i hi
    have hs := (mul_eq_zero.mp (all i (Finset.mem_univ i))).resolve_left hi.ne'
    have hn : ‖target i-prediction i‖ = 0 := by nlinarith only [hs]
    exact sub_eq_zero.mp (norm_eq_zero.mp hn)
  · intro all i _
    rcases (hp i).eq_or_lt with h | h
    · rw [← h,zero_mul]
    · rw [all i h,sub_self,norm_zero,zero_pow (by decide : (2:ℕ) ≠ 0),mul_zero]

theorem conditional_mean_minimizes_risk (p : W → ℝ) (target : W → V) (hp : ∀ i, 0 ≤ p i)
    (observe : W → O) (rule : O → V) :
    squaredRisk p target (conditionalMean p target observe ∘ observe) ≤
      squaredRisk p target (rule ∘ observe) := by
  rw [observation_loss_decomposition p target hp observe rule]
  exact le_add_of_nonneg_right (squared_risk_nonnegative _ _ _ hp)

theorem conditional_mean_minimizer_on_support (p : W → ℝ) (target : W → V) (hp : ∀ i, 0 ≤ p i)
    (observe : W → O) (rule : O → V) :
    squaredRisk p target (rule ∘ observe) =
      squaredRisk p target (conditionalMean p target observe ∘ observe) ↔
      ∀ i, 0 < p i → rule (observe i) = conditionalMean p target observe (observe i) := by
  rw [observation_loss_decomposition p target hp observe rule,add_eq_left,squared_risk_zero_iff _ _ _ hp]
  constructor <;> intro h i hi <;> exact (h i hi).symm

/-- Global variance is the within-fiber variance plus the squared displacement of fiber means. -/
theorem total_variance_by_observation (p : W → ℝ) (target : W → V) (hp : ∀ i, 0 ≤ p i)
    (observe : W → O) :
    squaredRisk p target (fun _ => cellMean Finset.univ p target) =
      squaredRisk p target (conditionalMean p target observe ∘ observe) +
      squaredRisk p (conditionalMean p target observe ∘ observe)
        (fun _ => cellMean Finset.univ p target) :=
  observation_loss_decomposition p target hp observe (fun _ => cellMean Finset.univ p target)

omit [Fintype O] [DecidableEq O] [InnerProductSpace ℝ V] in
/-- Two distinct positive-mass targets sharing the observable force positive error for every such predictor. -/
theorem indistinguishable_targets_force_positive_risk
    (p : W → ℝ) (target : W → V) (hp : ∀ i, 0 ≤ p i) (observe : W → O)
    (rule : O → V) (left right : W) (pLeft : 0 < p left) (pRight : 0 < p right)
    (sameObservation : observe left = observe right) (differentWrite : target left ≠ target right) :
    0 < squaredRisk p target (rule ∘ observe) := by
  have h := squared_risk_nonnegative p target (rule ∘ observe) hp
  refine lt_of_le_of_ne h ?_
  intro z
  have fits := (squared_risk_zero_iff p target (rule ∘ observe) hp).mp z.symm
  have a := fits left pLeft
  have b := fits right pRight
  change target left = rule (observe left) at a
  change target right = rule (observe right) at b
  rw [sameObservation] at a
  exact differentWrite (a.trans b.symm)

omit [Fintype O] [DecidableEq O] [InnerProductSpace ℝ V] in
theorem observation_exact_prediction_iff (p : W → ℝ) (target : W → V)
    (hp : ∀ i, 0 ≤ p i) (observe : W → O) :
    (∃ rule : O → V, squaredRisk p target (rule ∘ observe) = 0) ↔
      ∀ i j, 0 < p i → 0 < p j → observe i = observe j → target i = target j := by
  classical
  constructor
  · rintro ⟨rule,zero⟩ i j pi pj same
    have exactWorld := (squared_risk_zero_iff p target _ hp).mp zero
    have a := exactWorld i pi
    have b := exactWorld j pj
    change target i = rule (observe i) at a
    change target j = rule (observe j) at b
    rw [same] at a
    exact a.trans b.symm
  · intro identified
    let rule : O → V := fun o => if h : ∃ i, 0 < p i ∧ observe i = o then target (Classical.choose h) else 0
    refine ⟨rule,(squared_risk_zero_iff p target _ hp).mpr ?_⟩
    intro i pi
    have hasWorld : ∃ j, 0 < p j ∧ observe j = observe i := ⟨i,pi,rfl⟩
    change target i = rule (observe i)
    have spec := Classical.choose_spec hasWorld
    dsimp only [rule]
    rw [dif_pos hasWorld]
    exact identified i _ pi spec.1 spec.2.symm

/-- A seed with a world-independent law cannot reduce the risk of the conditional mean. -/
theorem independent_randomization_cannot_improve {S : Type*} [Fintype S]
    (p : W → ℝ) (target : W → V) (hp : ∀ i, 0 ≤ p i) (observe : W → O)
    (seedWeight : S → ℝ) (hSeed : ∀ s, 0 ≤ seedWeight s) (seedMass : ∑ s, seedWeight s = 1)
    (rule : S → O → V) :
    squaredRisk p target (conditionalMean p target observe ∘ observe) ≤
      ∑ s, seedWeight s * squaredRisk p target (rule s ∘ observe) := by
  calc
    _ = ∑ s, seedWeight s*squaredRisk p target (conditionalMean p target observe ∘ observe) := by
      rw [← Finset.sum_mul,seedMass,one_mul]
    _ ≤ _ := Finset.sum_le_sum fun s _ =>
      mul_le_mul_of_nonneg_left (conditional_mean_minimizes_risk p target hp observe (rule s)) (hSeed s)

variable [Fintype F] [DecidableEq F]

omit [Fintype O] in
/-- Every refinement gain equals the squared displacement of the conditional means. -/
theorem observation_refinement_gain (p : W → ℝ) (target : W → V) (hp : ∀ i, 0 ≤ p i)
    (coarse : W → O) (fine : W → F) (forget : F → O) (refines : coarse = forget ∘ fine) :
    squaredRisk p target (conditionalMean p target coarse ∘ coarse) -
      squaredRisk p target (conditionalMean p target fine ∘ fine) =
      squaredRisk p (conditionalMean p target fine ∘ fine) (conditionalMean p target coarse ∘ coarse) := by
  have split := observation_loss_decomposition p target hp fine (conditionalMean p target coarse ∘ forget)
  have pass : (conditionalMean p target coarse ∘ forget) ∘ fine =
      conditionalMean p target coarse ∘ coarse := by rw [refines]; rfl
  rw [pass] at split
  linarith only [split]

omit [Fintype O] in
theorem observation_refinement_strict_iff (p : W → ℝ) (target : W → V) (hp : ∀ i, 0 ≤ p i)
    (coarse : W → O) (fine : W → F) (forget : F → O) (refines : coarse = forget ∘ fine) :
    squaredRisk p target (conditionalMean p target fine ∘ fine) <
      squaredRisk p target (conditionalMean p target coarse ∘ coarse) ↔
      ∃ i, 0 < p i ∧ conditionalMean p target fine (fine i) ≠ conditionalMean p target coarse (coarse i) := by
  rw [← sub_pos,observation_refinement_gain p target hp coarse fine forget refines]
  rw [lt_iff_le_and_ne]
  have nonneg := squared_risk_nonnegative p (conditionalMean p target fine ∘ fine)
    (conditionalMean p target coarse ∘ coarse) hp
  rw [and_iff_right nonneg,ne_comm]
  simp only [ne_eq,squared_risk_zero_iff _ _ _ hp]
  push_neg
  rfl

end KAM.ObservationWriteRisk
