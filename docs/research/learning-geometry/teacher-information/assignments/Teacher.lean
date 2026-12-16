import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
One distinguished true label plus n alternatives. For probabilities assume 0 < m < 1
and strictly positive normalized conditional vectors p, q. Several algebraic
identities below need only a subset of these hypotheses.
-/
noncomputable section
open Real
namespace TeacherInfo
variable {n : ℕ}
abbrev Vec (n : ℕ) := Fin n → ℝ
def uniform (n : ℕ) : Vec n := fun _ => (n : ℝ)⁻¹
def shuffled (p : Vec n) (e : Equiv.Perm (Fin n)) : Vec n := fun i => p (e i)
def entropy (p : Vec n) := -(∑ i, p i * log (p i))
def kl (p q : Vec n) := ∑ i, p i * (log (p i) - log (q i))
def teacherEntropy (m : ℝ) (p : Vec n) :=
  -((1-m)*log (1-m) + ∑ i, (m*p i) * log (m*p i))
def teacherKL (m : ℝ) (p q : Vec n) :=
  (1-m)*(log (1-m) - log (1-m)) +
    ∑ i, (m*p i) * (log (m*p i) - log (m*q i))
def partition (b : ℝ) (z : Vec n) := exp b + ∑ i, exp (z i)
def studentLoss (m : ℝ) (p : Vec n) (b : ℝ) (z : Vec n) :=
  -((1-m)*log (exp b / partition b z) +
    ∑ i, (m*p i) * log (exp (z i) / partition b z))

theorem norm_teacher (m : ℝ) (p : Vec n) (hp : ∑ i, p i = 1) :
    (1-m) + ∑ i, m*p i = 1 := by
  rw [← Finset.mul_sum, hp]
  ring

theorem norm_shuffle (p : Vec n) (e : Equiv.Perm (Fin n)) (hp : ∑ i, p i = 1) :
    ∑ i, shuffled p e i = 1 := by
  exact (Equiv.sum_comp e p).trans hp

theorem entropy_shuffle (m : ℝ) (p : Vec n) (e : Equiv.Perm (Fin n)) :
    teacherEntropy m (shuffled p e) = teacherEntropy m p := by
  unfold teacherEntropy shuffled
  rw [Equiv.sum_comp e (fun i => m*p i * log (m*p i))]

theorem fixed_mass_kl (m : ℝ) (p q : Vec n)
    (hm : 0 < m) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) :
    teacherKL m p q = m * kl p q := by
  unfold teacherKL kl
  rw [sub_self, mul_zero, zero_add, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [log_mul hm.ne' (hp i).ne', log_mul hm.ne' (hq i).ne']
  ring

theorem uniform_kl (p : Vec n) (hp : ∑ i, p i = 1) :
    kl p (uniform n) = log (n : ℝ) - entropy p := by
  unfold kl uniform entropy
  simp_rw [log_inv, sub_neg_eq_add, mul_add]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, hp]
  ring

theorem split_entropy (m : ℝ) (p : Vec n)
    (hm : 0 < m) (hp : ∀ i, 0 < p i) (sp : ∑ i, p i = 1) :
    teacherEntropy m p = -((1-m)*log (1-m) + m*log m) + m*entropy p := by
  have h : ∀ i, m*p i * log (m*p i) =
      (m*log m)*p i + m*(p i * log (p i)) := by
    intro i
    rw [log_mul hm.ne' (hp i).ne']
    ring
  unfold teacherEntropy entropy
  simp_rw [h]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, sp]
  ring

theorem strict_kl (p q : Vec n) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1) (hne : p ≠ q) : 0 < kl p q := by
  have hex : ∃ i, p i ≠ q i := by
    by_contra h
    exact hne (funext fun i => by_contradiction (fun h' => h ⟨i,h'⟩))
  obtain ⟨j,hj⟩ := hex
  calc
    0 = ∑ i, (p i - q i) := by rw [Finset.sum_sub_distrib, sp, sq, sub_self]
    _ < _ := by
      refine Finset.sum_lt_sum ?_ ⟨j, Finset.mem_univ _, ?_⟩
      · intro i _
        have h := log_le_sub_one_of_pos (div_pos (hq i) (hp i))
        rw [log_div (hq i).ne' (hp i).ne'] at h
        have hh := mul_le_mul_of_nonneg_left h (hp i).le
        rw [mul_sub (p i) (q i / p i), mul_div_cancel₀ _ (hp i).ne'] at hh
        linarith
      · have h := log_lt_sub_one_of_pos (div_pos (hq j) (hp j))
          (fun hd => hj ((div_eq_one_iff_eq (hp j).ne').mp hd).symm)
        rw [log_div (hq j).ne' (hp j).ne'] at h
        have hh := mul_lt_mul_of_pos_left h (hp j)
        rw [mul_sub (p j) (q j / p j), mul_div_cancel₀ _ (hp j).ne'] at hh
        linarith

theorem partition_pos (b : ℝ) (z : Vec n) : 0 < partition b z :=
  add_pos_of_pos_of_nonneg (exp_pos _) (Finset.sum_nonneg fun _ _ => (exp_pos _).le)

theorem loss_formula (m : ℝ) (p : Vec n) (b : ℝ) (z : Vec n)
    (sp : ∑ i, p i = 1) :
    studentLoss m p b z = log (partition b z) - (1-m)*b - m*∑ i, p i*z i := by
  have h : ∀ v, log (exp v / partition b z) = v - log (partition b z) := by
    intro v
    rw [log_div (exp_pos _).ne' (partition_pos _ _).ne', log_exp]
  unfold studentLoss
  simp_rw [h, mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum, sp]
  simp_rw [mul_assoc m (p _) (z _)]
  rw [← Finset.mul_sum]
  ring

theorem loss_gap (m : ℝ) (p q : Vec n) (b : ℝ) (z : Vec n)
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1) :
    studentLoss m q b z - studentLoss m p b z = m*∑ i, (p i - q i)*z i := by
  rw [loss_formula _ _ _ _ sq, loss_formula _ _ _ _ sp]
  simp_rw [sub_mul, Finset.sum_sub_distrib]
  ring

theorem permutation_gap (m : ℝ) (p : Vec n) (b : ℝ) (z : Vec n)
    (e : Equiv.Perm (Fin n)) (sp : ∑ i, p i = 1) :
    studentLoss m (shuffled p e) b z - studentLoss m p b z =
      m*∑ i, (p i - p (e i))*z i :=
  loss_gap _ _ _ _ _ sp (norm_shuffle _ _ sp)

/-- Exact change in the loss gap for any finite logit movement, including the true class. -/
theorem gap_movement (m : ℝ) (p q : Vec n) (b c : ℝ) (z w : Vec n)
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1) :
    (studentLoss m q c w - studentLoss m p c w) -
      (studentLoss m q b z - studentLoss m p b z) = m*∑ i, (p i - q i)*(w i - z i) := by
  rw [loss_gap _ _ _ _ _ sp sq, loss_gap _ _ _ _ _ sp sq]
  simp_rw [mul_sub, Finset.sum_sub_distrib]
  rw [mul_sub]

theorem swap_gap (m : ℝ) (p : Vec n) (b : ℝ) (z : Vec n)
    (i j : Fin n) (h : i ≠ j) (sp : ∑ i, p i = 1) :
    studentLoss m (shuffled p (Equiv.swap i j)) b z - studentLoss m p b z =
      m*(p i - p j)*(z i - z j) := by
  have ht : ∀ k, (p k - p ((Equiv.swap i j) k))*z k =
      (if i = k then (p i - p j)*z i else 0) +
      (if j = k then (p j - p i)*z j else 0) := by
    intro k
    by_cases hi : k = i
    · subst k
      simp [h.symm]
    by_cases hj : k = j
    · subst k
      simp [h]
    simp [Equiv.swap_apply_of_ne_of_ne hi hj, Ne.symm hi, Ne.symm hj]
  rw [permutation_gap _ _ _ _ _ sp]
  simp_rw [ht]
  rw [Finset.sum_add_distrib]
  simp only [Finset.sum_ite_eq, Finset.mem_univ, if_true]
  ring

variable [NeZero n]
theorem uniform_pos (i : Fin n) : 0 < uniform n i :=
  inv_pos.mpr (Nat.cast_pos.mpr (NeZero.pos _))

theorem norm_uniform : ∑ i, uniform n i = 1 := by
  simp only [uniform, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact mul_inv_cancel₀ (Nat.cast_pos.mpr (NeZero.pos _)).ne'

theorem entropy_uniform : entropy (uniform n) = log (n : ℝ) := by
  have h := uniform_kl (uniform n) norm_uniform
  have hz : kl (uniform n) (uniform n) = 0 := by simp [kl]
  linarith

theorem smoothing_cost (m : ℝ) (p : Vec n)
    (hm : 0 < m) (hp : ∀ i, 0 < p i) (sp : ∑ i, p i = 1) :
    teacherKL m p (uniform n) = m*(log (n : ℝ) - entropy p) := by
  rw [fixed_mass_kl _ _ _ hm hp uniform_pos, uniform_kl _ sp]

theorem smoothing_entropy (m : ℝ) (p : Vec n)
    (hm : 0 < m) (hp : ∀ i, 0 < p i) (sp : ∑ i, p i = 1) :
    teacherEntropy m (uniform n) - teacherEntropy m p = teacherKL m p (uniform n) := by
  rw [split_entropy _ _ hm uniform_pos norm_uniform, split_entropy _ _ hm hp sp,
    smoothing_cost _ _ hm hp sp, entropy_uniform]
  ring

theorem smoothing_strict (m : ℝ) (p : Vec n)
    (hm : 0 < m) (hp : ∀ i, 0 < p i) (sp : ∑ i, p i = 1) (hne : p ≠ uniform n) :
    0 < teacherKL m p (uniform n) := by
  rw [fixed_mass_kl _ _ _ hm hp uniform_pos]
  exact mul_pos hm (strict_kl p _ hp uniform_pos sp norm_uniform hne)

/-- A balanced family of permutations sends each conditional probability
to each coordinate with the same frequency. Only the resulting means are needed. -/
theorem balanced_loss {k : ℕ} (m : ℝ) (p : Vec n) (b : ℝ) (z : Vec n)
    (e : Fin k → Equiv.Perm (Fin n)) (sp : ∑ i, p i = 1)
    (hb : ∀ i, ∑ j, p (e j i) = (k : ℝ)*uniform n i) :
    ∑ j, studentLoss m (shuffled p (e j)) b z =
      (k : ℝ) * studentLoss m (uniform n) b z := by
  have h : ∀ j, studentLoss m (shuffled p (e j)) b z =
      log (partition b z) - (1-m)*b - m*∑ i, p (e j i)*z i :=
    fun j => loss_formula _ _ _ _ (norm_shuffle _ _ sp)
  simp_rw [h]
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, ← Finset.mul_sum, Finset.sum_comm]
  simp_rw [← Finset.sum_mul, hb, mul_assoc (k : ℝ)]
  rw [← Finset.mul_sum, loss_formula _ _ _ _ norm_uniform]
  ring

theorem cyclic_loss (m : ℝ) (p : Vec n) (b : ℝ) (z : Vec n) (sp : ∑ i, p i = 1) :
    ∑ j : Fin n, studentLoss m (shuffled p (Equiv.addRight j)) b z =
      (n : ℝ)*studentLoss m (uniform n) b z := by
  refine balanced_loss _ _ _ _ (fun j => Equiv.addRight j) sp ?_
  intro i
  change ∑ j, p (Equiv.addLeft i j) = (n : ℝ)*(n : ℝ)⁻¹
  rw [Equiv.sum_comp, sp, mul_inv_cancel₀ (Nat.cast_pos.mpr (NeZero.pos _)).ne']

omit [NeZero n] in
/-- Slope of the loss difference for changing one alternative logit. -/
theorem gap_slope (m : ℝ) (p q : Vec n) (b : ℝ) (z : Vec n)
    (i : Fin n) (t : ℝ) (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1) :
    let w : Vec n := fun j => z j + if i = j then t else 0
    (studentLoss m q b w - studentLoss m p b w) -
      (studentLoss m q b z - studentLoss m p b z) = t*(m*(p i - q i)) := by
  dsimp only
  rw [gap_movement _ _ _ _ _ _ _ sp sq]
  simp only [add_sub_cancel_left, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, if_true]
  ring

/-- Every permutation has the same squared slope gap against uniform smoothing. -/
theorem squared_slopes (m : ℝ) (p : Vec n) (e : Equiv.Perm (Fin n)) (sp : ∑ i, p i = 1) :
    ∑ i, (m*(uniform n i - shuffled p e i))^2 =
      m^2*((∑ i, p i^2) - (n : ℝ)⁻¹) := by
  have h : ∀ i, (m*(uniform n i - shuffled p e i))^2 =
      m^2*((p (e i))^2 - (2*(n : ℝ)⁻¹)*p (e i) + (n : ℝ)⁻¹*uniform n i) := by
    intro i
    unfold shuffled uniform
    ring
  simp_rw [h]
  rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum, ← Finset.mul_sum, Equiv.sum_comp e (fun i => p i^2),
    Equiv.sum_comp e p, sp, norm_uniform]
  ring

def studentKL (m : ℝ) (p : Vec n) (b : ℝ) (z : Vec n) :=
  (1-m)*(log (1-m) - log (exp b / partition b z)) +
    ∑ i, (m*p i)*(log (m*p i) - log (exp (z i) / partition b z))

omit [NeZero n] in
theorem kl_loss_entropy (m : ℝ) (p : Vec n) (b : ℝ) (z : Vec n) :
    studentKL m p b z = studentLoss m p b z - teacherEntropy m p := by
  unfold studentKL teacherEntropy studentLoss
  simp_rw [mul_sub, Finset.sum_sub_distrib]
  ring

/-- The expected cross-entropy is unchanged by replacing a balanced shuffle
by uniform smoothing. The expected KL also includes the lost target information. -/
theorem balanced_kl {k : ℕ} (m : ℝ) (p : Vec n) (b : ℝ) (z : Vec n)
    (e : Fin k → Equiv.Perm (Fin n))
    (hm : 0 < m) (hp : ∀ i, 0 < p i) (sp : ∑ i, p i = 1)
    (hb : ∀ i, ∑ j, p (e j i) = (k : ℝ)*uniform n i) :
    ∑ j, studentKL m (shuffled p (e j)) b z =
      (k : ℝ)*(studentKL m (uniform n) b z + teacherKL m p (uniform n)) := by
  simp_rw [kl_loss_entropy, entropy_shuffle]
  rw [Finset.sum_sub_distrib, balanced_loss _ _ _ _ _ sp hb,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    ← smoothing_entropy _ _ hm hp sp]
  ring

end TeacherInfo

#print axioms TeacherInfo.norm_teacher
#print axioms TeacherInfo.norm_shuffle
#print axioms TeacherInfo.entropy_shuffle
#print axioms TeacherInfo.fixed_mass_kl
#print axioms TeacherInfo.uniform_kl
#print axioms TeacherInfo.split_entropy
#print axioms TeacherInfo.strict_kl
#print axioms TeacherInfo.partition_pos
#print axioms TeacherInfo.loss_formula
#print axioms TeacherInfo.loss_gap
#print axioms TeacherInfo.permutation_gap
#print axioms TeacherInfo.gap_movement
#print axioms TeacherInfo.swap_gap
#print axioms TeacherInfo.uniform_pos
#print axioms TeacherInfo.norm_uniform
#print axioms TeacherInfo.entropy_uniform
#print axioms TeacherInfo.smoothing_cost
#print axioms TeacherInfo.smoothing_entropy
#print axioms TeacherInfo.smoothing_strict
#print axioms TeacherInfo.balanced_loss
#print axioms TeacherInfo.cyclic_loss
#print axioms TeacherInfo.gap_slope
#print axioms TeacherInfo.squared_slopes
#print axioms TeacherInfo.kl_loss_entropy
#print axioms TeacherInfo.balanced_kl
