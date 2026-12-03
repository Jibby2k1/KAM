import ExposureRay
import Mathlib.Topology.Order.IntermediateValue

namespace KAM.ScalarJointCoverage

open KAM.ExposedKeyWrite Filter

variable {G Q V : Type*} [Fintype G] [Nonempty G]
variable [NormedAddCommGroup Q] [NormedSpace ℝ Q]
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Scores from fixed keys are real linear functionals of a common unrestricted query. -/
noncomputable def fixedWrite (score : G → Q →L[ℝ] ℝ) (w : G → ℝ) (y : G → V) (q : Q) : V :=
  write w (fun i => score i q) y

def ScoreCover (score : G → Q →L[ℝ] ℝ) (exposed : Finset G) : Prop :=
  ∀ q, ∃ i ∈ exposed, ∀ j, score j q ≤ score i q

def StrictlyExposes (score : G → Q →L[ℝ] ℝ) (i : G) : Prop :=
  ∃ q, ∀ j, j ≠ i → score j q < score i q

theorem fixed_write_continuous (score : G → Q →L[ℝ] ℝ) (w : G → ℝ) (y : G → V)
    (positive : ∀ i, 0 < w i) : Continuous (fixedWrite score w y) := by
  have term (i : G) :
      Continuous (fun q => scoreMass w (fun j => score j q) i) :=
    continuous_const.mul (Real.continuous_exp.comp (score i).continuous)
  have denom : Continuous (fun q => normalizer w (fun i => score i q)) :=
    continuous_finset_sum _ (fun i _ => term i)
  have prob (i : G) : Continuous (fun q => probability w (fun j => score j q) i) :=
    (term i).div denom (fun q => (positive_normalizer w (fun j => score j q) positive).ne')
  exact continuous_finset_sum _ (fun i _ => (prob i).smul continuous_const)

omit [Nonempty G] in
theorem exposed_payload_in_write_closure (score : G → Q →L[ℝ] ℝ) (w : G → ℝ)
    (y : G → V) (positive : ∀ i, 0 < w i) (i : G) (exposure : StrictlyExposes score i) :
    y i ∈ closure (Set.range (fixedWrite score w y)) := by
  classical
  obtain ⟨q, strictly⟩ := exposure
  have ray : Tendsto (fun t : ℝ => fixedWrite score w y (t • q)) atTop (nhds (y i)) := by
    simpa only [fixedWrite, map_smul, smul_eq_mul] using
      strict_exposure_write_limit w (fun j => score j q) y positive i strictly
  exact mem_closure_of_tendsto ray (Eventually.of_forall (fun t => Set.mem_range_self (t • q)))

theorem scalar_write_in_payoff_interval (score : G → Q →L[ℝ] ℝ) (w y : G → ℝ)
    (positive : ∀ i, 0 < w i) (lo hi : ℝ)
    (lower : ∀ i, lo ≤ y i) (upper : ∀ i, y i ≤ hi) (q : Q) :
    fixedWrite score w y q ∈ Set.Icc lo hi := by
  let s := fun i => score i q
  have comparison (f g : G → ℝ) (order : ∀ i, f i ≤ g i) :
      (∑ i, probability w s i * f i) ≤ ∑ i, probability w s i * g i :=
    Finset.sum_le_sum (fun i _ =>
      mul_le_mul_of_nonneg_left (order i) (positive_probability w s positive i).le)
  have hLo := comparison (fun _ => lo) y lower
  have hHi := comparison y (fun _ => hi) upper
  rw [← Finset.sum_mul, sum_probability w s positive, one_mul] at hLo hHi
  exact ⟨hLo, hHi⟩

omit [Nonempty G] in
theorem scalar_upper_endpoint_iff (score : G → Q →L[ℝ] ℝ) (w y : G → ℝ)
    (positive : ∀ i, 0 < w i) (exposed : Finset G)
    (cover : ScoreCover score exposed)
    (eachExposed : ∀ i ∈ exposed, StrictlyExposes score i)
    (hi : ℝ) (upper : ∀ i, y i ≤ hi) :
    hi ∈ closure (Set.range (fixedWrite score w y)) ↔ ∃ i ∈ exposed, y i = hi := by
  constructor
  · intro endpoint
    by_contra noMaximum
    have nonempty : exposed.Nonempty := by
      obtain ⟨i, member, _⟩ := cover 0
      exact ⟨i, member⟩
    have strictly (i : G) (member : i ∈ exposed) : y i < hi :=
      lt_of_le_of_ne (upper i) (fun eq => noMaximum ⟨i, member, eq⟩)
    let gap := exposedDeficit w y hi exposed nonempty
    have gapPos : 0 < gap := exposed_deficit_strict w y positive hi exposed nonempty strictly
    have closureBound : closure (Set.range (fixedWrite score w y)) ⊆ Set.Iic (hi - gap) := by
      apply closure_minimal _ isClosed_Iic
      rintro x ⟨q, rfl⟩
      exact exposed_scalar_write_upper w (fun i => score i q) y positive hi upper
        exposed nonempty (cover q)
    have contra : hi ≤ hi - gap := closureBound endpoint
    linarith only [contra, gapPos]
  · rintro ⟨i, member, rfl⟩
    exact exposed_payload_in_write_closure score w y positive i (eachExposed i member)

omit [Nonempty G] in
private theorem fixed_write_neg_payoff (score : G → Q →L[ℝ] ℝ) (w y : G → ℝ) (q : Q) :
    fixedWrite score w (fun i => -y i) q = -fixedWrite score w y q := by
  simp only [fixedWrite, write, smul_neg, Finset.sum_neg_distrib]

omit [Nonempty G] in
theorem scalar_lower_endpoint_iff (score : G → Q →L[ℝ] ℝ) (w y : G → ℝ)
    (positive : ∀ i, 0 < w i) (exposed : Finset G)
    (cover : ScoreCover score exposed)
    (eachExposed : ∀ i ∈ exposed, StrictlyExposes score i)
    (lo : ℝ) (lower : ∀ i, lo ≤ y i) :
    lo ∈ closure (Set.range (fixedWrite score w y)) ↔ ∃ i ∈ exposed, y i = lo := by
  constructor
  · intro endpoint
    have mapped : -lo ∈ closure ((fun x : ℝ => -x) '' Set.range (fixedWrite score w y)) :=
      image_closure_subset_closure_image continuous_neg ⟨lo, endpoint, rfl⟩
    rw [← Set.range_comp] at mapped
    have reflected : (fun x : ℝ => -x) ∘ fixedWrite score w y =
        fixedWrite score w (fun i => -y i) :=
      funext (fun q => (fixed_write_neg_payoff score w y q).symm)
    rw [reflected] at mapped
    obtain ⟨i, member, equal⟩ :=
      (scalar_upper_endpoint_iff score w (fun i => -y i) positive exposed cover eachExposed
        (-lo) (fun i => neg_le_neg (lower i))).mp mapped
    exact ⟨i, member, neg_injective equal⟩
  · rintro ⟨i, member, rfl⟩
    exact exposed_payload_in_write_closure score w y positive i (eachExposed i member)

/-- A continuous scalar observable takes each strictly intermediate value at a finite query. -/
theorem finite_intermediate_value (observable : Q → ℝ) (cont : Continuous observable)
    (lo x hi : ℝ) (haveLo : lo ∈ closure (Set.range observable))
    (haveHi : hi ∈ closure (Set.range observable)) (above : lo < x) (below : x < hi) :
    x ∈ Set.range observable := by
  obtain ⟨_, lowPoint, left, rfl⟩ := (mem_closure_iff.mp haveLo) (Set.Iio x) isOpen_Iio above
  obtain ⟨_, highPoint, right, rfl⟩ := (mem_closure_iff.mp haveHi) (Set.Ioi x) isOpen_Ioi below
  let path := fun t : ℝ => (1 - t) • left + t • right
  have pathCont : Continuous path :=
    ((continuous_const.sub continuous_id).smul continuous_const).add
      (continuous_id.smul continuous_const)
  have ends : x ∈ Set.Icc ((observable ∘ path) 0) ((observable ∘ path) 1) := by
    simpa only [Function.comp_apply, path, sub_zero, one_smul, zero_smul, add_zero, sub_self,
      zero_add] using (show x ∈ Set.Icc (observable left) (observable right)
        from ⟨lowPoint.le, highPoint.le⟩)
  obtain ⟨t, _, value⟩ := intermediate_value_Icc (show (0 : ℝ) ≤ 1 by norm_num)
    ((cont.comp pathCont).continuousOn) ends
  exact ⟨path t, value⟩

/-- The scalar closure fills exactly the payoff interval when both extrema have exposed witnesses. -/
theorem scalar_closure_full_interval_iff (score : G → Q →L[ℝ] ℝ) (w y : G → ℝ)
    (positive : ∀ i, 0 < w i) (exposed : Finset G)
    (cover : ScoreCover score exposed)
    (eachExposed : ∀ i ∈ exposed, StrictlyExposes score i)
    (lo hi : ℝ) (ordered : lo ≤ hi) (lower : ∀ i, lo ≤ y i) (upper : ∀ i, y i ≤ hi) :
    closure (Set.range (fixedWrite score w y)) = Set.Icc lo hi ↔
      (∃ i ∈ exposed, y i = lo) ∧ (∃ i ∈ exposed, y i = hi) := by
  have loEndpoint := scalar_lower_endpoint_iff score w y positive exposed cover eachExposed lo lower
  have hiEndpoint := scalar_upper_endpoint_iff score w y positive exposed cover eachExposed hi upper
  constructor
  · intro closureEq
    exact ⟨loEndpoint.mp (closureEq.symm ▸ ⟨le_rfl, ordered⟩),
      hiEndpoint.mp (closureEq.symm ▸ ⟨ordered, le_rfl⟩)⟩
  · rintro ⟨exposedLo, exposedHi⟩
    have low := loEndpoint.mpr exposedLo
    have high := hiEndpoint.mpr exposedHi
    apply Set.Subset.antisymm
    · apply closure_minimal _ isClosed_Icc
      rintro x ⟨q, rfl⟩
      exact scalar_write_in_payoff_interval score w y positive lo hi lower upper q
    · intro x hx
      rcases lt_or_eq_of_le hx.1 with above | rfl
      · rcases lt_or_eq_of_le hx.2 with below | rfl
        · exact subset_closure (finite_intermediate_value _ (fixed_write_continuous score w y positive)
            lo x hi low high above below)
        · exact high
      · exact low

end KAM.ScalarJointCoverage
