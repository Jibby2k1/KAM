import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

open Finset Real
noncomputable section
namespace Bucket

variable {K B : Type*} [Fintype K] [DecidableEq B] {p q : K → ℝ} {t : K} {f : K → B}

/-- Take f to be a first byte, or any deterministic label. -/
def mass (f : K → B) (p : K → ℝ) (b : B) := ∑ k with f k = b, p k

def surprise (r : ℝ) := -log r

theorem nonnegative (f : K → B) (hp : ∀ i, 0 ≤ p i) (b : B) : 0 ≤ mass f p b :=
  sum_nonneg (fun k _ => hp k)

theorem total [Fintype B] (f : K → B) (p : K → ℝ) :
    ∑ b, mass f p b = ∑ i, p i := sum_fiberwise univ f p

theorem normalized [Fintype B] (f : K → B) (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) :
    (∀ b, 0 ≤ mass f p b) ∧ ∑ b, mass f p b = 1 :=
  ⟨nonnegative f hp, (total f p).trans hs⟩

theorem dominates (f : K → B) (hp : ∀ i, 0 ≤ p i) (t : K) :
    p t ≤ mass f p (f t) :=
  single_le_sum (fun k _ => hp k) (mem_filter.mpr ⟨mem_univ t, rfl⟩)

theorem target_pos (f : K → B) (hp : ∀ i, 0 ≤ p i) (ht : 0 < p t) :
    0 < mass f p (f t) := ht.trans_le (dominates f hp t)

theorem conditional_sum (f : K → B) (p : K → ℝ) {b : B} (hb : 0 < mass f p b) :
    ∑ i with f i = b, p i / mass f p b = 1 := by
  simp only [div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ hb.ne'

theorem conditional_range (f : K → B) (hp : ∀ i, 0 ≤ p i) (ht : 0 < p t) :
    p t / mass f p (f t) ∈ Set.Ioc (0:ℝ) 1 := by
  have hb := target_pos f hp ht
  exact ⟨div_pos ht hb, (div_le_iff₀ hb).mpr (by rw [one_mul]; exact dominates f hp t)⟩

theorem no_larger (f : K → B) (hp : ∀ i, 0 ≤ p i) (ht : 0 < p t) :
    surprise (mass f p (f t)) ≤ surprise (p t) :=
  neg_le_neg (log_le_log ht (dominates f hp t))

theorem gap (f : K → B) (hp : ∀ i, 0 ≤ p i) (ht : 0 < p t) :
    surprise (p t) - surprise (mass f p (f t)) = surprise (p t / mass f p (f t)) := by
  unfold surprise
  rw [log_div ht.ne' (target_pos f hp ht).ne']
  ring

theorem equal_iff (f : K → B) (hp : ∀ i, 0 ≤ p i) (ht : 0 < p t) :
    surprise (mass f p (f t)) = surprise (p t) ↔
      ∀ j, f j = f t → j ≠ t → p j = 0 := by
  constructor
  · intro he j hj hne
    by_contra hn
    have hs : p t < mass f p (f t) :=
      single_lt_sum hne (mem_filter.mpr ⟨mem_univ t, rfl⟩)
        (mem_filter.mpr ⟨mem_univ j, hj⟩) (lt_of_le_of_ne (hp j) (Ne.symm hn))
        (fun k _ _ => hp k)
    exact (neg_lt_neg (log_lt_log ht hs)).ne he
  · intro he
    have hm : mass f p (f t) = p t :=
      sum_eq_single t (fun j hj hne => he j (mem_filter.mp hj).2 hne)
        (fun h => (h (mem_filter.mpr ⟨mem_univ t,rfl⟩)).elim)
    rw [hm]

/-- Expected log loss at one prefix under weights q and forecast p. -/
def cross {J : Type*} [Fintype J] (q p : J → ℝ) := ∑ i, q i * surprise (p i)

section
variable [Fintype B]

theorem regroup (f : K → B) (q p : K → ℝ) :
    ∑ k, q k * surprise (mass f p (f k)) = cross (mass f q) (mass f p) := by
  unfold cross
  rw [← sum_fiberwise univ f (fun k => q k * surprise (mass f p (f k)))]
  refine sum_congr rfl ?_
  intro b _
  unfold mass
  rw [sum_mul]
  exact sum_congr rfl fun i hi => by simp only [(mem_filter.mp hi).2]

/-- Zero true weight is allowed. Positive true weight requires positive forecast mass. -/
theorem expected (f : K → B) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hs : ∀ i, 0 < q i → 0 < p i) :
    cross q p - cross (mass f q) (mass f p) =
      ∑ i, q i * surprise (p i / mass f p (f i)) ∧
    cross (mass f q) (mass f p) ≤ cross q p := by
  rw [← regroup]
  unfold cross
  constructor
  · rw [← sum_sub_distrib]
    refine sum_congr rfl ?_
    intro i _
    rcases (hq i).eq_or_lt with h|h
    · simp [← h]
    · rw [← mul_sub, gap f hp (hs i h)]
  · refine sum_le_sum ?_
    intro i _
    rcases (hq i).eq_or_lt with h|h
    · simp [← h]
    · exact mul_le_mul_of_nonneg_left (no_larger f hp (hs i h)) h.le

theorem entropy (f : K → B) (hp : ∀ i, 0 ≤ p i) :
    cross p p - cross (mass f p) (mass f p) =
      ∑ i, p i * surprise (p i / mass f p (f i)) ∧
    cross (mass f p) (mass f p) ≤ cross p p :=
  expected f hp hp (fun _ h => h)

end

/-- Two tokens start with byte 97, the last with byte 98. -/
def first (i : Fin 3) : Fin 256 := if i = 2 then 98 else 97
def left (i : Fin 3) : ℝ := if i = 0 then 4/10 else if i = 1 then 1/10 else 5/10
def right (i : Fin 3) : ℝ := if i = 0 then 3/10 else if i = 1 then 5/10 else 2/10

theorem distributions :
    (∀ i, 0 < left i ∧ 0 < right i) ∧ ∑ i, left i = 1 ∧ ∑ i, right i = 1 := by
  constructor
  · intro i
    unfold left right
    split_ifs <;> constructor <;> norm_num
  · norm_num [Fin.sum_univ_three, left, right,
      show (2:Fin 3) ≠ 0 by decide, show (2:Fin 3) ≠ 1 by decide]

theorem byte_values :
    mass first left (first 0) = 1/2 ∧ mass first right (first 0) = 4/5 := by
  norm_num [mass, sum_filter, Fin.sum_univ_three, first, left, right,
    show (2:Fin 3) ≠ 0 by decide, show (2:Fin 3) ≠ 1 by decide,
    show (0:Fin 3) ≠ 2 by decide, show (1:Fin 3) ≠ 2 by decide,
    show (98:Fin 256) ≠ 97 by decide]

theorem reversal :
    surprise (left 0) < surprise (right 0) ∧
    surprise (mass first right (first 0)) < surprise (mass first left (first 0)) := by
  rw [byte_values.1, byte_values.2]
  constructor
  · exact neg_lt_neg (log_lt_log (by norm_num [right]) (by norm_num [right, left]))
  · exact neg_lt_neg (log_lt_log (by norm_num) (by norm_num))

end Bucket

#print axioms Bucket.nonnegative
#print axioms Bucket.total
#print axioms Bucket.normalized
#print axioms Bucket.dominates
#print axioms Bucket.target_pos
#print axioms Bucket.conditional_sum
#print axioms Bucket.conditional_range
#print axioms Bucket.no_larger
#print axioms Bucket.gap
#print axioms Bucket.equal_iff
#print axioms Bucket.regroup
#print axioms Bucket.expected
#print axioms Bucket.entropy
#print axioms Bucket.distributions
#print axioms Bucket.byte_values
#print axioms Bucket.reversal
