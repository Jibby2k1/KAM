import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! The four scores are V minus W logit gaps in original, value-swap,
cue-swap and double-swap order. Success requires strict signs + - - +.
A single real bias may depend on the quartet but must be shared by its
four views. No access to such a bias is presumed at prediction time. -/

namespace PreferenceCeiling
noncomputable section

structure Four where
  z0 : ℝ
  z1 : ℝ
  z2 : ℝ
  z3 : ℝ

def μ (z : Four) := (z.z0 + z.z1 + z.z2 + z.z3)/4
def v (z : Four) := (z.z0 - z.z1 + z.z2 - z.z3)/4
def c (z : Four) := (z.z0 + z.z1 - z.z2 - z.z3)/4
def D (z : Four) := (z.z0 - z.z1 - z.z2 + z.z3)/4

def P (z : Four) := min z.z0 z.z3
def N (z : Four) := max z.z1 z.z2
def center (z : Four) := -(P z + N z)/2
def best (z : Four) := (P z - N z)/2
def margin (z : Four) (b : ℝ) := min (P z + b) (-(N z + b))

def wins (z : Four) (b : ℝ) : Prop :=
  0 < z.z0+b ∧ z.z1+b < 0 ∧ z.z2+b < 0 ∧ 0 < z.z3+b

def feasible (z : Four) : Prop := ∃ b, wins z b

/-- The minimum is over all four signed margins, including ties. -/
theorem margin_iff (z : Four) (b t : ℝ) :
    t ≤ margin z b ↔
    t ≤ z.z0+b ∧ t ≤ -(z.z1+b) ∧ t ≤ -(z.z2+b) ∧ t ≤ z.z3+b := by
  rw [margin,le_min_iff]
  constructor
  · rintro ⟨h,k⟩
    unfold P at h
    unfold N at k
    have a := min_le_left z.z0 z.z3
    have d := min_le_right z.z0 z.z3
    have e := le_max_left z.z1 z.z2
    have f := le_max_right z.z1 z.z2
    exact ⟨by linarith,by linarith,by linarith,by linarith⟩
  · rintro ⟨h,i,j,k⟩
    have l : t-b ≤ P z := le_min (by linarith) (by linarith)
    have r : N z ≤ -t-b := max_le (by linarith) (by linarith)
    exact ⟨by linarith,by linarith⟩

theorem bias_interval (z : Four) (b : ℝ) :
    wins z b ↔ -P z < b ∧ b < -N z := by
  unfold wins
  have a : -P z < b ↔ -b < min z.z0 z.z3 := by unfold P; constructor <;> intro h <;> linarith
  have d : b < -N z ↔ max z.z1 z.z2 < -b := by unfold N; constructor <;> intro h <;> linarith
  rw [a,d,lt_min_iff,max_lt_iff]
  constructor
  · rintro ⟨h,i,j,k⟩
    exact ⟨⟨by linarith,by linarith⟩,by linarith,by linarith⟩
  · rintro ⟨⟨h,k⟩,i,j⟩
    exact ⟨by linarith,by linarith,by linarith,by linarith⟩

theorem wins_iff (z : Four) (b : ℝ) : wins z b ↔ 0 < margin z b := by
  rw [bias_interval,margin,lt_min_iff]
  constructor <;> rintro ⟨h,k⟩ <;> exact ⟨by linarith,by linarith⟩

/-- The whole margin curve, even when no common bias will suffice. -/
theorem tent (z : Four) (b : ℝ) : margin z b = best z - |b - center z| := by
  unfold margin best center
  rw [min_def]
  split
  · rw [abs_of_nonpos (by linarith)]
    ring
  · rw [abs_of_nonneg (by linarith)]
    ring

theorem attained (z : Four) : margin z (center z) = best z := by
  rw [tent,sub_self,abs_zero,sub_zero]

theorem upper_bound (z : Four) (b : ℝ) : margin z b ≤ best z := by
  rw [tent]
  exact sub_le_self _ (abs_nonneg _)

theorem unique_maximizer (z : Four) (b : ℝ) :
    margin z b = best z ↔ b = center z := by
  rw [tent]
  constructor
  · intro h
    exact sub_eq_zero.mp (abs_eq_zero.mp (by linarith : |b-center z| = 0))
  · intro h
    rw [h,sub_self,abs_zero,sub_zero]

theorem order_test (z : Four) :
    feasible z ↔ max z.z1 z.z2 < min z.z0 z.z3 := by
  change feasible z ↔ N z < P z
  constructor
  · rintro ⟨b,h⟩
    obtain ⟨i,j⟩ := (bias_interval z b).mp h
    linarith
  · intro h
    refine ⟨center z,(wins_iff _ _).mpr ?_⟩
    rw [attained,best]
    linarith

/-- The four cross-pair half-differences are D ± v and D ± c. -/
theorem cross_pairs (z : Four) :
    D z + v z = (z.z0-z.z1)/2 ∧ D z - v z = (z.z3-z.z2)/2 ∧
    D z + c z = (z.z0-z.z2)/2 ∧ D z - c z = (z.z3-z.z1)/2 := by
  unfold D v c
  exact ⟨by ring,by ring,by ring,by ring⟩

theorem decomposition (z : Four) : best z = D z - max |v z| |c z| := by
  obtain ⟨a,d,e,f⟩ := cross_pairs z
  apply le_antisymm
  · suffices h : max |v z| |c z| ≤ D z - best z by linarith
    have h0 : P z ≤ z.z0 := min_le_left _ _
    have h3 : P z ≤ z.z3 := min_le_right _ _
    have h1 : z.z1 ≤ N z := le_max_left _ _
    have h2 : z.z2 ≤ N z := le_max_right _ _
    unfold best
    exact max_le (abs_le.mpr ⟨by linarith,by linarith⟩) (abs_le.mpr ⟨by linarith,by linarith⟩)
  · obtain ⟨w,x⟩ := abs_le.mp (le_max_left |v z| |c z|)
    obtain ⟨y,t⟩ := abs_le.mp (le_max_right |v z| |c z|)
    unfold best P N
    rw [min_def z.z0 z.z3,max_def z.z1 z.z2]
    split <;> split <;> linarith

theorem exact_optimum (z : Four) :
    margin z (center z) = D z - max |v z| |c z| ∧
    ∀ b, margin z b ≤ D z - max |v z| |c z| := by
  rw [← decomposition]
  exact ⟨attained z,upper_bound z⟩

theorem coefficient_test (z : Four) :
    feasible z ↔ max |v z| |c z| < D z := by
  rw [order_test]
  change N z < P z ↔ _
  have h := decomposition z
  unfold best at h
  constructor <;> intro k <;> linarith

theorem strict_tolerance (z : Four) (t : ℝ) :
    (∃ b, t < margin z b) ↔ t < D z - max |v z| |c z| := by
  rw [← decomposition]
  constructor
  · rintro ⟨b,h⟩
    exact h.trans_le (upper_bound z b)
  · intro h
    exact ⟨center z,by rw [attained]; exact h⟩

theorem centered_test (z : Four) :
    wins z (-μ z) ↔ |(-μ z)-center z| < D z - max |v z| |c z| := by
  rw [wins_iff,tent,decomposition,sub_pos]

def transform (z : Four) (f : ℝ → ℝ) : Four :=
  ⟨f z.z0,f z.z1,f z.z2,f z.z3⟩

theorem strictly_increasing (z : Four) (f : ℝ → ℝ) (hf : StrictMono f) :
    feasible (transform z f) ↔ feasible z := by
  rw [order_test,order_test]
  dsimp only [transform]
  rw [← hf.monotone.map_max,← hf.monotone.map_min,hf.lt_iff_lt]

theorem positive_slope (z : Four) (s t : ℝ) (hs : 0 < s) :
    feasible (transform z (fun x => s*x+t)) ↔ feasible z := by
  apply strictly_increasing
  intro x y h
  exact add_lt_add_right (mul_lt_mul_of_pos_left h hs) t

theorem mean_subtraction_can_fail :
    let z : Four := ⟨5/2,-1,-1,-1/2⟩
    μ z = 0 ∧ ¬ wins z (-μ z) ∧
    center z = 3/4 ∧ margin z (center z) = 1/4 ∧ wins z (center z) := by
  norm_num [μ,wins,center,P,N,margin,min_def,max_def]

theorem same_mean_and_interaction :
    let good : Four := ⟨5,3,3,5⟩
    let tie : Four := ⟨6,2,4,4⟩
    let bad : Four := ⟨7,1,5,3⟩
    μ good = 4 ∧ μ tie = 4 ∧ μ bad = 4 ∧
    D good = 1 ∧ D tie = 1 ∧ D bad = 1 ∧
    best good = 1 ∧ best tie = 0 ∧ best bad = -1 ∧
    feasible good ∧ ¬ feasible tie ∧ ¬ feasible bad := by
  simp only [order_test]
  norm_num [μ,D,best,P,N,min_def,max_def]

#print axioms margin_iff
#print axioms bias_interval
#print axioms wins_iff
#print axioms tent
#print axioms attained
#print axioms upper_bound
#print axioms unique_maximizer
#print axioms order_test
#print axioms cross_pairs
#print axioms decomposition
#print axioms exact_optimum
#print axioms coefficient_test
#print axioms strict_tolerance
#print axioms centered_test
#print axioms strictly_increasing
#print axioms positive_slope
#print axioms mean_subtraction_can_fail
#print axioms same_mean_and_interaction
end
end PreferenceCeiling
