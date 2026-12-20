import SetMass
import Steps

noncomputable section
namespace SetMass
open Finset Gain

variable {V I J F : Type} [Fintype V] [DecidableEq V] [Fintype I]

def logits (r : I → Row V) (i : I) := (r i).z
def hits (r : I → Row V) (i : I) := label (r i)

def categorical (r : I → Row V) (w h : I → ℝ) (t : ℝ) :=
  ∑ i, w i * (-Real.log ((r i).p (r i).y) - -Real.log (edit (r i) (t*h i) (r i).y))

theorem reduction (r : I → Row V) (w h : I → ℝ) (t : ℝ) :
    categorical r w h t = saving w (hits r) (logits r) h t := by
  simp only [categorical, token_saving, saving, loss, hits, logits, mul_sub, sum_sub_distrib]

theorem exact_change (r : I → Row V) (w h : I → ℝ) (t : ℝ) :
    categorical r w h t =
      t * moment w (hits r) (logits r) h - penalty w (logits r) h t := by
  rw [reduction, exact_saving]

theorem bound (r : I → Row V) (w h : I → ℝ) (hw : ∀ i, 0 ≤ w i) (t : ℝ) :
    t * moment w (hits r) (logits r) h - t ^ 2 * power w h / 8 ≤ categorical r w h t ∧
    categorical r w h t ≤ t * moment w (hits r) (logits r) h := by
  rw [reduction]
  exact saving_bounds _ _ _ _ _ hw

theorem improvement_iff (r : I → Row V) (w h : I → ℝ) (hw : ∀ i, 0 ≤ w i) :
    (∃ t, 0 < categorical r w h t) ↔ moment w (hits r) (logits r) h ≠ 0 := by
  simp only [reduction, some_improvement_iff _ _ _ _ hw]

theorem positive_iff (r : I → Row V) (w h : I → ℝ) (hw : ∀ i, 0 ≤ w i) :
    (∃ t, 0 < t ∧ 0 < categorical r w h t) ↔ 0 < moment w (hits r) (logits r) h := by
  constructor
  · rintro ⟨t,ht,hc⟩
    exact pos_of_mul_pos_right (lt_of_lt_of_le hc (bound r w h hw t).2) ht.le
  · intro hm
    have hp : 0 < power w h := by
      rcases (power_nonnegative w h hw).eq_or_lt with h0 | hp
      · exact (hm.ne' (null_direction w (hits r) (logits r) h hw h0.symm 0).1).elim
      exact hp
    refine ⟨step (moment w (hits r) (logits r) h) (power w h),
      div_pos (mul_pos (by norm_num) hm) hp, ?_⟩
    rw [reduction]
    exact lt_of_lt_of_le (div_pos (mul_pos (by norm_num) (sq_pos_of_pos hm)) hp)
      (oracle_step w _ _ h hw hp)

variable [Fintype F]
def combine (x : I → F → ℝ) (a : F → ℝ) (i : I) := ∑ k, x i k * a k
def witness (r : I → Row V) (w : I → ℝ) (x : I → F → ℝ) (k : F) :=
  moment w (hits r) (logits r) (fun i => x i k)

theorem linear_moment (r : I → Row V) (w : I → ℝ) (x : I → F → ℝ) (a : F → ℝ) :
    moment w (hits r) (logits r) (combine x a) = ∑ k, witness r w x k * a k := by
  simp only [witness, moment, combine, mul_sum, sum_mul, mul_assoc]
  rw [sum_comm]

theorem linear_iff (r : I → Row V) (w : I → ℝ) (x : I → F → ℝ) (hw : ∀ i, 0 ≤ w i) :
    (∃ a t, 0 < t ∧ 0 < categorical r w (combine x a) t) ↔ ∃ k, witness r w x k ≠ 0 := by
  classical
  simp only [positive_iff r w _ hw, linear_moment]
  constructor
  · rintro ⟨a,h⟩
    by_contra! h0
    simp [h0] at h
  · rintro ⟨k,hk⟩
    refine ⟨witness r w x, ?_⟩
    exact sum_pos' (fun j _ => mul_self_nonneg _) ⟨k,mem_univ _,mul_self_pos.mpr hk⟩

def kernel (x y : F → ℝ) := ∑ k, x k * y k

theorem kernel_prediction (r : I → Row V) (w : I → ℝ)
    (x : I → F → ℝ) (x' : J → F → ℝ) (j : J) :
    combine x' (witness r w x) j =
    ∑ i, w i * (hits r i - prob (logits r i)) * kernel (x' j) (x i) := by
  simp only [combine, witness, moment, kernel, mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro k _
  ring

variable [Fintype J]
theorem transfer_iff (r : I → Row V) (w : I → ℝ) (x : I → F → ℝ)
    (r' : J → Row V) (w' : J → ℝ) (x' : J → F → ℝ) (hw' : ∀ j, 0 ≤ w' j) :
    (∃ t, 0 < t ∧ 0 < categorical r' w' (combine x' (witness r w x)) t) ↔
      0 < kernel (witness r' w' x') (witness r w x) := by
  rw [positive_iff _ _ _ hw', linear_moment, kernel]

theorem transfer_cost (r : I → Row V) (w : I → ℝ) (x : I → F → ℝ)
    (r' : J → Row V) (w' : J → ℝ) (x' : J → F → ℝ) (hw' : ∀ j, 0 ≤ w' j)
    (hb : 0 < power w' (combine x' (witness r w x)))
    (hc : kernel (witness r' w' x') (witness r w x) ≤ 0) {t : ℝ} (ht : 0 < t) :
    categorical r' w' (combine x' (witness r w x)) t < 0 := by
  rw [reduction]
  apply wrong_sign _ _ _ _ _ hw' hb ht.ne'
  rw [linear_moment]
  exact mul_nonpos_of_nonneg_of_nonpos ht.le hc

variable [DecidableEq F]
def group (g : I → F) (i : I) (k : F) : ℝ := if g i = k then 1 else 0

omit [Fintype F] in
theorem group_effect (r : I → Row V) (w : I → ℝ) (g : I → F) (k : F) :
    witness r w (group g) k =
      (∑ i ∈ univ.filter (fun i => g i = k), w i * hits r i) -
      ∑ i ∈ univ.filter (fun i => g i = k), w i * prob (logits r i) := by
  rw [← sum_sub_distrib, sum_filter]
  apply sum_congr rfl
  intro i _
  unfold group
  by_cases h : g i = k <;> simp [h, mul_sub]

theorem group_calibration (r : I → Row V) (w : I → ℝ) (g : I → F) (hw : ∀ i, 0 ≤ w i) :
    (∀ k, (∑ i ∈ univ.filter (fun i => g i = k), w i * hits r i) =
      ∑ i ∈ univ.filter (fun i => g i = k), w i * prob (logits r i)) ↔
    ∀ a : F → ℝ, ∀ t : ℝ, categorical r w (fun i => a (g i)) t ≤ 0 := by
  have hc : ∀ a : F → ℝ, combine (group g) a = fun i => a (g i) := by
    intro a
    funext i
    simp [combine, group]
  constructor
  · intro h a t
    have hm : moment w (hits r) (logits r) (combine (group g) a) = 0 := by
      rw [linear_moment]
      simp [group_effect,h]
    rw [← hc a]
    exact (bound r _ _ hw t).2.trans (by rw [hm, mul_zero])
  · intro h k
    rw [← sub_eq_zero, ← group_effect]
    by_contra he
    obtain ⟨a,t,_,hp⟩ := (linear_iff r w (group g) hw).mpr ⟨k,he⟩
    rw [hc] at hp
    exact hp.not_ge (h a t)
#print axioms reduction
#print axioms exact_change
#print axioms bound
#print axioms improvement_iff
#print axioms positive_iff
#print axioms linear_moment
#print axioms linear_iff
#print axioms kernel_prediction
#print axioms transfer_iff
#print axioms transfer_cost
#print axioms group_effect
#print axioms group_calibration
end SetMass
