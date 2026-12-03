import FractionalRidgeTangent
import RidgeQuotaSelection

namespace KAM.FractionalQuotaCertificate

open Matrix RidgeQuotaSpectral RidgeQuotaSelection FractionalRidgeTangent
open scoped BigOperators

variable {D I T G : Type*}

def feasible [Fintype I] [DecidableEq G] (stratum : I → G) (quota : G → ℕ) (x : I → ℝ) : Prop :=
  (∀ i, 0 ≤ x i ∧ x i ≤ 1) ∧
    ∀ g, (∑ i ∈ Finset.univ.filter (fun i => stratum i = g), x i) = (quota g : ℝ)

private theorem weighted_top_fiber [DecidableEq I] (s top : Finset I)
    (p x : I → ℝ) (hin : top ⊆ s) (hnon : ∀ i, 0 ≤ p i)
    (horder : ∀ i ∈ s \ top, ∀ j ∈ top, p i ≤ p j)
    (hx : ∀ i, 0 ≤ x i ∧ x i ≤ 1)
    (hweight : (∑ i ∈ s, x i) = (top.card : ℝ)) :
    (∑ i ∈ s, x i * p i) ≤ ∑ i ∈ top, p i := by
  have pivot : ∃ c : ℝ, (∀ i ∈ s \ top, p i ≤ c) ∧ (∀ i ∈ top, c ≤ p i) := by
    by_cases h : (s \ top).Nonempty
    · obtain ⟨i, hi, hmax⟩ := Finset.exists_max_image _ p h
      exact ⟨p i, hmax, horder i hi⟩
    · exact ⟨0, fun i hi => (h ⟨i, hi⟩).elim, fun i _ => hnon i⟩
  obtain ⟨c, hlow, hhigh⟩ := pivot
  have h1 : (∑ i ∈ s \ top, x i * (p i - c)) ≤ 0 :=
    Finset.sum_nonpos fun i hi => mul_nonpos_of_nonneg_of_nonpos (hx i).1 (sub_nonpos.mpr (hlow i hi))
  have h2 : (∑ i ∈ top, x i * (p i - c)) ≤ ∑ i ∈ top, (p i - c) := by
    apply Finset.sum_le_sum
    intro i hi
    simpa only [one_mul] using mul_le_mul_of_nonneg_right (hx i).2 (sub_nonneg.mpr (hhigh i hi))
  have hsplit := Finset.sum_sdiff (f := fun i => x i * (p i - c)) hin
  have hleft : (∑ i ∈ s, x i * (p i - c)) =
      (∑ i ∈ s, x i * p i) - (top.card : ℝ) * c := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hweight]
  rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul] at h2
  linarith

theorem fractional_top_quota_upper [Fintype I] [Fintype T] [Fintype G]
    [DecidableEq I] [DecidableEq G] (B : Matrix T I ℝ)
    (stratum : I → G) (quota : G → ℕ) (top : G → Finset I) (x : I → ℝ)
    (hsize : ∀ g, (top g).card = quota g)
    (hmembership : ∀ g, ∀ i ∈ top g, stratum i = g)
    (horder : ∀ g i, stratum i = g → i ∉ top g → ∀ j ∈ top g, columnEnergy B i ≤ columnEnergy B j)
    (hx : feasible stratum quota x) :
    (∑ i, x i * columnEnergy B i) ≤ quotaMass B top := by
  rw [← Finset.sum_fiberwise Finset.univ stratum (fun i => x i * columnEnergy B i)]
  apply Finset.sum_le_sum
  intro g _
  apply weighted_top_fiber _ _ (columnEnergy B) x
  · intro i hi
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ i, hmembership g i hi⟩
  · intro i
    exact Finset.sum_nonneg fun _ _ => sq_nonneg _
  · intro i hi j hj
    obtain ⟨in_filter, outside⟩ := Finset.mem_sdiff.mp hi
    exact horder g i (Finset.mem_filter.mp in_filter).2 outside j hj
  · exact hx.1
  · rw [hsize]
    exact hx.2 g

theorem fractional_top_quota_attained [Fintype I] [Fintype T] [Fintype G]
    [DecidableEq I] [DecidableEq G] (B : Matrix T I ℝ)
    (stratum : I → G) (quota : G → ℕ) (top : G → Finset I)
    (hsize : ∀ g, (top g).card = quota g)
    (hmembership : ∀ g, ∀ i ∈ top g, stratum i = g) :
    ∃ y : I → ℝ, feasible stratum quota y ∧ (∀ i, y i = 0 ∨ y i = 1) ∧
      (∑ i, y i * columnEnergy B i) = quotaMass B top := by
  let s := Finset.univ.biUnion top
  let y : I → ℝ := fun i => if i ∈ s then 1 else 0
  obtain ⟨hcounts, hmass⟩ := top_quota_sets_realize_mass B stratum quota top hsize hmembership
  refine ⟨y, ⟨fun i => ?_, fun g => ?_⟩, fun i => ?_, ?_⟩
  · dsimp [y]
    split <;> norm_num
  · have hfilter : (Finset.univ.filter (fun i => stratum i = g)).filter (fun i => i ∈ s) =
        s.filter (fun i => stratum i = g) := by
      ext i
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, and_comm]
    change (∑ i ∈ Finset.univ.filter (fun i => stratum i = g), if i ∈ s then (1 : ℝ) else 0) = _
    rw [← Finset.sum_filter, hfilter, Finset.sum_const, nsmul_eq_mul, mul_one, hcounts]
  · by_cases hi : i ∈ s
    · right
      simp [y, hi]
    · left
      simp [y, hi]
  · simp only [y, ite_mul, one_mul, zero_mul, ← Finset.sum_filter, Finset.filter_mem_eq_inter,
      Finset.univ_inter]
    exact hmass

noncomputable def ceiling [Fintype D] [Fintype I] [Fintype T] [Fintype G] [DecidableEq D]
    (H0 : Matrix D D ℝ) (a : I → D → ℝ) (b z : T → D → ℝ) (top : G → Finset I) : ℝ :=
  residual H0 a b (fun _ => 0) - baseTrial H0 b z + quotaMass (sensitivity a z) top

theorem fractional_global_gain_upper [Fintype D] [Fintype I] [Fintype T] [Fintype G]
    [DecidableEq I] [DecidableEq G] [DecidableEq D] {H0 : Matrix D D ℝ}
    (h0 : H0.PosDef) (a : I → D → ℝ) (b z : T → D → ℝ)
    (stratum : I → G) (quota : G → ℕ) (top : G → Finset I) (y : I → ℝ)
    (hsize : ∀ g, (top g).card = quota g)
    (hmembership : ∀ g, ∀ i ∈ top g, stratum i = g)
    (horder : ∀ g i, stratum i = g → i ∉ top g → ∀ j ∈ top g,
      columnEnergy (sensitivity a z) i ≤ columnEnergy (sensitivity a z) j)
    (hy : feasible stratum quota y) :
    gain H0 a b y ≤ ceiling H0 a b z top := by
  apply (arbitrary_trial_gain_upper h0 a b z y (fun i => (hy.1 i).1)).trans
  unfold ceiling
  apply add_le_add_left
  exact fractional_top_quota_upper (sensitivity a z) stratum quota top y hsize hmembership horder hy

theorem certificate_gap_decomposition [Fintype D] [Fintype I] [Fintype T] [Fintype G]
    [DecidableEq D] {H0 : Matrix D D ℝ}
    (h0 : H0.PosDef) (a : I → D → ℝ) (b z : T → D → ℝ)
    (x : I → ℝ) (hx : ∀ i, 0 ≤ x i) (top : G → Finset I) :
    ceiling H0 a b z top - gain H0 a b x =
      (∑ t, quad (precision H0 a x) (z t - solution H0 a x b t)) +
      (quotaMass (sensitivity a z) top - exposureMass a x z) := by
  unfold ceiling gain
  linarith [residual_trial_gap h0 a b z x hx]

theorem exact_solve_ceiling_is_tangent [Fintype D] [Fintype I] [Fintype T] [Fintype G]
    [DecidableEq D] {H0 : Matrix D D ℝ} (h0 : H0.PosDef) (a : I → D → ℝ)
    (b : T → D → ℝ) (x : I → ℝ) (hx : ∀ i, 0 ≤ x i) (top : G → Finset I) :
    ceiling H0 a b (solution H0 a x b) top =
      gain H0 a b x + (quotaMass (sensitivity a (solution H0 a x b)) top -
        exposureMass a x (solution H0 a x b)) := by
  have hd := certificate_gap_decomposition h0 a b (solution H0 a x b) x hx top
  simp only [sub_self, quad, mulVec_zero, dotProduct_zero, Finset.sum_const_zero, zero_add] at hd
  linarith

theorem zero_gap_gives_global_fractional_optimum
    [Fintype D] [Fintype I] [Fintype T] [Fintype G]
    [DecidableEq I] [DecidableEq G] [DecidableEq D] {H0 : Matrix D D ℝ}
    (h0 : H0.PosDef) (a : I → D → ℝ) (b : T → D → ℝ)
    (stratum : I → G) (quota : G → ℕ) (top : G → Finset I) (x : I → ℝ)
    (hx : feasible stratum quota x)
    (hsize : ∀ g, (top g).card = quota g)
    (hmembership : ∀ g, ∀ i ∈ top g, stratum i = g)
    (horder : ∀ g i, stratum i = g → i ∉ top g → ∀ j ∈ top g,
      columnEnergy (sensitivity a (solution H0 a x b)) i ≤
      columnEnergy (sensitivity a (solution H0 a x b)) j)
    (hmass : exposureMass a x (solution H0 a x b) = quotaMass (sensitivity a (solution H0 a x b)) top) :
    ∀ y, feasible stratum quota y → gain H0 a b y ≤ gain H0 a b x := by
  intro y hy
  let z := solution H0 a x b
  have hd := certificate_gap_decomposition h0 a b z x (fun i => (hx.1 i).1) top
  simp only [z, sub_self, quad, mulVec_zero, dotProduct_zero, Finset.sum_const_zero,
    hmass, add_zero] at hd
  have hg := fractional_global_gain_upper h0 a b z stratum quota top y hsize hmembership horder hy
  exact hg.trans_eq (sub_eq_zero.mp hd)

end KAM.FractionalQuotaCertificate
