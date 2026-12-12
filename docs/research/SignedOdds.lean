import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A four-cell binary prediction law. The four equally weighted event rates
are a, b, 1-a and 1-b. Scores below are sums of four natural-log losses.
A common signed slope c acts on both rows. A product reverses its sign in
the second row. No restriction ties the two intercepts A and B.
-/
namespace SignedOdds
noncomputable section

def loss (p l : ℝ) := Real.log (1 + Real.exp l) - p*l

def entropy (p : ℝ) := -p * Real.log p - (1-p) * Real.log (1-p)
def logit (p : ℝ) := Real.log p - Real.log (1-p)
def sigmoid (l : ℝ) := Real.exp l / (1+Real.exp l)
def mean (a b : ℝ) := (a+b)/2
def center (a b : ℝ) := (logit a + logit b)/2
def slope (a b : ℝ) := (logit a - logit b)/2

def total (a b x y u v : ℝ) :=
  loss a x + loss b y + loss (1-a) u + loss (1-b) v

def additive (a b A B c : ℝ) := total a b (A+c) (A-c) (B+c) (B-c)
def product (a b A B c : ℝ) := total a b (A+c) (A-c) (B-c) (B+c)

/-- Main cancellation holds for arbitrary real logits. -/
theorem cancellation (a b A B c : ℝ) :
    additive a b A B c = additive (mean a b) (mean a b) A B c := by
  unfold additive total mean loss
  ring

/-- If the two rows have different total weights, even with the same
balance within each row, cancellation can fail by an explicit linear term. -/
theorem weight_shift (a b A B c u v : ℝ) :
    let r := mean a b
    u*((loss a (A+c) + loss b (A-c)) - (loss r (A+c) + loss r (A-c))) +
      v*((loss (1-a) (B+c) + loss (1-b) (B-c)) -
        (loss (1-r) (B+c) + loss (1-r) (B-c))) =
      (v-u)*(a-b)*c := by
  unfold mean loss
  dsimp only
  ring

theorem sigmoid_properties (l : ℝ) :
    0 < sigmoid l ∧ sigmoid l < 1 ∧
    1 - sigmoid l = 1 / (1+Real.exp l) ∧ logit (sigmoid l) = l := by
  have h := Real.exp_pos l
  have d : 0 < 1 + Real.exp l := by linarith
  have e : 1 - sigmoid l = 1 / (1+Real.exp l) := by
    unfold sigmoid
    field_simp
    ring
  refine ⟨div_pos h d, (div_lt_one d).mpr (by linarith), e, ?_⟩
  unfold logit
  rw [e]
  unfold sigmoid
  rw [Real.log_div h.ne' d.ne', Real.log_exp, Real.log_div one_ne_zero d.ne', Real.log_one]
  ring

theorem sigmoid_logit {p : ℝ} (hp : 0 < p) (hP : p < 1) :
    sigmoid (logit p) = p := by
  have k := sub_pos.mpr hP
  unfold sigmoid logit
  rw [Real.exp_sub, Real.exp_log hp, Real.exp_log k]
  have d : 0 < 1 + p / (1-p) := by linarith [div_pos hp k]
  rw [div_eq_iff d.ne']
  field_simp
  ring

theorem logistic_loss (p l : ℝ) :
    loss p l =
      -p * Real.log (sigmoid l) - (1-p) * Real.log (1-sigmoid l) := by
  have h := Real.exp_pos l
  have d : 0 < 1 + Real.exp l := by linarith
  rw [(sigmoid_properties l).2.2.1]
  unfold loss sigmoid
  rw [Real.log_div h.ne' d.ne', Real.log_exp, Real.log_div one_ne_zero d.ne', Real.log_one]
  ring

theorem entropy_attained {p : ℝ} (hp : 0 < p) (hP : p < 1) :
    loss p (logit p) = entropy p := by
  rw [logistic_loss, sigmoid_logit hp hP]
  rfl

/-- Supporting-line inequality with its equality condition. -/
theorem log_support {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    p*(Real.log q - Real.log p) ≤ q-p ∧
    (p*(Real.log q - Real.log p) = q-p → p = q) := by
  constructor
  · have h := mul_le_mul_of_nonneg_left
      (Real.log_le_sub_one_of_pos (div_pos hq hp)) hp.le
    rw [Real.log_div hq.ne' hp.ne', mul_sub p (q/p), mul_div_cancel₀ _ hp.ne'] at h
    linarith
  · intro e
    by_contra hn
    have h := mul_lt_mul_of_pos_left
      (Real.log_lt_sub_one_of_pos (div_pos hq hp)
        (fun k => hn ((div_eq_one_iff_eq hp.ne').mp k).symm)) hp
    rw [Real.log_div hq.ne' hp.ne', mul_sub p (q/p), mul_div_cancel₀ _ hp.ne'] at h
    linarith

theorem loss_bound {p : ℝ} (hp : 0 < p) (hP : p < 1) (l : ℝ) :
    entropy p ≤ loss p l ∧ (entropy p = loss p l ↔ p = sigmoid l) := by
  have h := sigmoid_properties l
  have e := log_support hp h.1
  have f := log_support (sub_pos.mpr hP) (sub_pos.mpr h.2.1)
  rw [logistic_loss]
  unfold entropy
  refine ⟨by linarith [e.1, f.1], ?_⟩
  constructor
  · intro he
    exact e.2 (by linarith [e.1,f.1])
  · intro he
    rw [he]

theorem complement (p : ℝ) :
    entropy (1-p) = entropy p ∧ logit (1-p) = -logit p := by
  unfold entropy logit
  rw [show 1-(1-p)=p by ring]
  constructor <;> ring

variable {a b : ℝ} (ha : 0 < a) (hA : a < 1) (hb : 0 < b) (hB : b < 1)

include ha hA hb hB in
theorem mean_interior : 0 < mean a b ∧ mean a b < 1 := by
  unfold mean
  constructor <;> linarith

include ha hA hb hB in
/-- No choice of common slope can beat the best blind forecast. -/
theorem additive_floor (A B c : ℝ) :
    4 * entropy (mean a b) ≤ additive a b A B c := by
  rw [cancellation]
  unfold additive total
  have r := mean_interior ha hA hb hB
  have pos := sub_pos.mpr r.2
  have lt : 1 - mean a b < 1 := by linarith [r.1]
  linarith [(loss_bound r.1 r.2 (A+c)).1, (loss_bound r.1 r.2 (A-c)).1,
    (loss_bound pos lt (B+c)).1, (loss_bound pos lt (B-c)).1, (complement (mean a b)).1]

include ha hA hb hB in
theorem blind_attains :
    additive a b (logit (mean a b)) (logit (1-mean a b)) 0 = 4*entropy (mean a b) := by
  rw [cancellation]
  unfold additive total
  have r := mean_interior ha hA hb hB
  have lt : 1 - mean a b < 1 := by linarith [r.1]
  simp only [add_zero, sub_zero, entropy_attained r.1 r.2,
    entropy_attained (sub_pos.mpr r.2) lt, (complement (mean a b)).1]
  ring

theorem interaction_logits (a b : ℝ) :
    center a b + slope a b = logit a ∧ center a b - slope a b = logit b ∧
    -center a b - slope a b = logit (1-a) ∧ -center a b + slope a b = logit (1-b) := by
  rw [(complement a).2, (complement b).2]
  unfold center slope
  constructor
  · ring
  refine ⟨by ring, by ring, by ring⟩

include ha hA hb hB in
theorem product_attains :
    product a b (center a b) (-center a b) (slope a b) = 2*entropy a + 2*entropy b := by
  have e := interaction_logits a b
  unfold product total
  rw [e.1,e.2.1,e.2.2.1,e.2.2.2, entropy_attained ha hA, entropy_attained hb hB,
    entropy_attained (sub_pos.mpr hA) (by linarith),
    entropy_attained (sub_pos.mpr hB) (by linarith), (complement a).1, (complement b).1]
  ring

include ha hA hb hB in
theorem full_floor (x y u v : ℝ) :
    2*entropy a + 2*entropy b ≤ total a b x y u v := by
  unfold total
  linarith [(loss_bound ha hA x).1, (loss_bound hb hB y).1,
    (loss_bound (sub_pos.mpr hA) (by linarith) u).1,
    (loss_bound (sub_pos.mpr hB) (by linarith) v).1, (complement a).1, (complement b).1]

include ha hA hb hB in
/-- The attainable excess is strictly positive for unequal posteriors. -/
theorem strict_gap (ne : a ≠ b) :
    2*entropy a + 2*entropy b < 4*entropy (mean a b) := by
  have r := mean_interior ha hA hb hB
  let u := logit (mean a b)
  have x := loss_bound ha hA u
  have y := loss_bound hb hB u
  have e : loss a u + loss b u = 2 * entropy (mean a b) := by
    rw [← entropy_attained r.1 r.2]
    change loss a u + loss b u = 2 * loss (mean a b) u
    unfold loss mean
    ring
  by_contra! h
  exact ne ((x.2.mp (by linarith [x.1,y.1])).trans (y.2.mp (by linarith [x.1,y.1])).symm)

include ha hA hb hB in
theorem strict_advantage (ne : a ≠ b) (A B c : ℝ) :
    product a b (center a b) (-center a b) (slope a b) < additive a b A B c := by
  rw [product_attains ha hA hb hB]
  exact (strict_gap ha hA hb hB ne).trans_le (additive_floor ha hA hb hB A B c)

/-- Reversing the event law leaves the common-slope reader unchanged in risk.
It changes the loss of a frozen product reader by exactly the signed interaction. -/
theorem reversal_contrast (a b A B c : ℝ) :
    additive b a A B c = additive a b A B c ∧
    product b a A B c - product a b A B c = 4*(a-b)*c := by
  unfold additive product total loss
  constructor <;> ring

include ha hA hb hB in
/-- Averaging the original and reversed laws removes the information
in W, so no single frozen prediction vector can beat the blind optimum
on average over those two laws. -/
theorem reversal_floor (x y u v : ℝ) :
    2 * (4*entropy (mean a b)) ≤ total a b x y u v + total b a x y u v := by
  have r := mean_interior ha hA hb hB
  have equality : total a b x y u v + total b a x y u v =
      2 * total (mean a b) (mean a b) x y u v := by
    unfold total loss mean
    ring
  rw [equality]
  linarith [full_floor r.1 r.2 r.1 r.2 x y u v]

include ha hA hb hB in
/-- If any frozen head beats the blind oracle on the original law, its
loss on the reversed law exceeds the same floor by at least that gain. -/
theorem reversal_penalty (x y u v : ℝ) {margin : ℝ}
    (win : margin ≤ 4*entropy (mean a b) - total a b x y u v) :
    margin ≤ total b a x y u v - 4*entropy (mean a b) := by
  linarith [reversal_floor ha hA hb hB x y u v]

include ha hA hb hB in
theorem product_reverses (ne : a ≠ b) :
    4*entropy (mean a b) < product b a (center a b) (-center a b) (slope a b) := by
  have k := strict_gap ha hA hb hB ne
  rw [← product_attains ha hA hb hB] at k
  unfold product at *
  linarith [reversal_floor ha hA hb hB (center a b+slope a b) (center a b-slope a b)
    (-center a b-slope a b) (-center a b+slope a b)]

#print axioms cancellation
#print axioms weight_shift
#print axioms sigmoid_properties
#print axioms sigmoid_logit
#print axioms logistic_loss
#print axioms entropy_attained
#print axioms log_support
#print axioms loss_bound
#print axioms complement
#print axioms mean_interior
#print axioms additive_floor
#print axioms blind_attains
#print axioms interaction_logits
#print axioms product_attains
#print axioms full_floor
#print axioms strict_gap
#print axioms strict_advantage
#print axioms reversal_contrast
#print axioms reversal_floor
#print axioms reversal_penalty
#print axioms product_reverses
end
end SignedOdds
