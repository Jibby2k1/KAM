import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-! Exact finite changes at a fixed normalized input, scalar output projection. -/
noncomputable section
namespace Transport
open Real Finset
variable {ι : Type} [Fintype ι]

structure Row (ι : Type) [Fintype ι] where
  a : ι → ℝ
  nn : ∀ i, 0 ≤ a i
  mass : ∑ i, a i = 1

def avg (p : Row ι) (v : ι → ℝ) := ∑ i, p.a i * v i
def tv (p q : Row ι) := (∑ i, |q.a i - p.a i|) / 2
def selector (p q : Row ι) (i : ι) : ℝ := if p.a i ≤ q.a i then 1 else 0

theorem avg_const (p : Row ι) (c : ℝ) : avg p (fun _ => c) = c := by
  rw [avg, ← sum_mul, p.mass, one_mul]

theorem avg_sub (p : Row ι) (u v : ι → ℝ) :
    avg p (fun i => u i - v i) = avg p u - avg p v := by
  simp only [avg, mul_sub, sum_sub_distrib]

theorem avg_nonneg (p : Row ι) {v : ι → ℝ} (h : ∀ i, 0 ≤ v i) : 0 ≤ avg p v :=
  sum_nonneg (fun i _ => mul_nonneg (p.nn i) (h i))

theorem avg_bounds (p : Row ι) {v : ι → ℝ} {a b : ℝ} (h : ∀ i, a ≤ v i ∧ v i ≤ b) :
    a ≤ avg p v ∧ avg p v ≤ b := by
  constructor
  · calc
      _ = avg p (fun _ => a) := (avg_const _ _).symm
      _ ≤ _ := sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i).1 (p.nn i)
  · calc
      _ ≤ avg p (fun _ => b) := sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i).2 (p.nn i)
      _ = _ := avg_const _ _

theorem selector_range (p q : Row ι) (i : ι) :
    0 ≤ selector p q i ∧ selector p q i ≤ 1 := by
  unfold selector
  split <;> simp

theorem tv_selector (p q : Row ι) : tv p q = avg q (selector p q) - avg p (selector p q) := by
  have H (i : ι) : |q.a i - p.a i| =
      2 * (q.a i * selector p q i - p.a i * selector p q i) - (q.a i - p.a i) := by
    by_cases h : p.a i ≤ q.a i
    · rw [abs_of_nonneg (sub_nonneg.mpr h), selector, if_pos h]; ring
    · rw [abs_of_neg (sub_neg.mpr (lt_of_not_ge h)), selector, if_neg h]; ring
  simp only [tv, H, sum_sub_distrib, ← mul_sum, p.mass, q.mass, avg]
  ring

theorem tv_nonneg (p q : Row ι) : 0 ≤ tv p q :=
  div_nonneg (sum_nonneg fun _ _ => abs_nonneg _) (by norm_num)

theorem row_bound (p q : Row ι) (v : ι → ℝ) {a b : ℝ} (h : ∀ i, a ≤ v i ∧ v i ≤ b) :
    |avg q v - avg p v| ≤ tv p q * (b-a) := by
  let c := (b+a)/2
  have H (i : ι) : |v i - c| ≤ (b-a)/2 := by
    rw [abs_le]
    dsimp [c]
    constructor <;> linarith [(h i).1, (h i).2]
  have recenter : avg q v - avg p v = ∑ i, (q.a i - p.a i) * (v i - c) := by
    simp only [sub_mul, mul_sub, sum_sub_distrib, ← sum_mul, p.mass, q.mass, avg]
    ring
  rw [recenter]
  calc
    _ ≤ ∑ i, |(q.a i - p.a i) * (v i - c)| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, |q.a i - p.a i| * ((b-a)/2) := by
      apply sum_le_sum
      intro i _
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (H i) (abs_nonneg _)
    _ = _ := by rw [← sum_mul, tv]; ring

/-- Residual, output bias, and head response in a fixed output coordinate. -/
def out (h : ℝ) (p : Row ι) (b : ℝ) (v : ι → ℝ) := h + b + avg p v
def rect (u a b c : ℝ) := c - a - b + u

def mixed (p q : Row ι) (v w : ι → ℝ) :=
  ∑ i, (q.a i - p.a i) * (w i - v i)

theorem mixed_formula (p q : Row ι) (v w : ι → ℝ) :
    mixed p q v w = avg q (fun i => w i - v i) - avg p (fun i => w i - v i) := by
  simp only [mixed, sub_mul, sum_sub_distrib, avg]

theorem mixed_out (h b d : ℝ) (p q : Row ι) (v w : ι → ℝ) :
    rect (out h p b v) (out h q b v) (out h p d w) (out h q d w) = mixed p q v w := by
  rw [mixed_formula, avg_sub, avg_sub]
  unfold rect out
  ring

theorem mixed_intercepts (p q : Row ι) (v w : ι → ℝ) (a b : ℝ) :
    mixed p q (fun i => v i + a) (fun i => w i + b) = mixed p q v w := by
  have H (r : Row ι) (u : ι → ℝ) (c : ℝ) :
      avg r (fun i => u i + c) = avg r u + c := by
    simp only [avg, mul_add, sum_add_distrib, ← sum_mul, r.mass, one_mul]
  simp only [mixed_formula, avg_sub, H]
  ring

theorem reciprocal (p q : Row ι) (v w : ι → ℝ) :
    mixed p q v w = mixed q p w v := by
  apply sum_congr rfl
  intro i _
  ring

theorem mixed_bound (p q : Row ι) (v w : ι → ℝ) {a b : ℝ}
    (h : ∀ i, a ≤ w i - v i ∧ w i - v i ≤ b) :
    |mixed p q v w| ≤ tv p q * (b-a) := by
  rw [mixed_formula]
  exact row_bound p q _ h

theorem mixed_constant (p q : Row ι) (v w : ι → ℝ) (c : ℝ)
    (h : ∀ i, w i - v i = c) : mixed p q v w = 0 := by
  rw [mixed_formula, funext h, avg_const, avg_const, sub_self]

variable {H : Type} [Fintype H]
/-- The attention module, before feedforward or subsequent normalization. -/
def layer (h : ℝ) (p : H → Row ι) (b : ℝ) (v : H → ι → ℝ) :=
    h + b + ∑ j, avg (p j) (v j)

theorem layer_formula (h b d : ℝ) (p q : H → Row ι) (v w : H → ι → ℝ) :
    rect (layer h p b v) (layer h q b v) (layer h p d w) (layer h q d w) =
      ∑ j, mixed (p j) (q j) (v j) (w j) := by
  simp only [layer, rect, mixed_formula, avg_sub, sum_sub_distrib]
  ring

theorem layer_bound (h b d : ℝ) (p q : H → Row ι) (v w : H → ι → ℝ) (l u : H → ℝ)
    (hr : ∀ j i, l j ≤ w j i - v j i ∧ w j i - v j i ≤ u j) :
    |rect (layer h p b v) (layer h q b v) (layer h p d w) (layer h q d w)| ≤
      ∑ j, tv (p j) (q j) * (u j - l j) := by
  rw [layer_formula]
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => mixed_bound _ _ _ _ (hr j))

def z (s : ι → ℝ) := ∑ i, exp (s i)
variable [Nonempty ι]

theorem z_pos (s : ι → ℝ) : 0 < z s :=
  sum_pos (fun _ _ => exp_pos _) univ_nonempty

def soft (s : ι → ℝ) : Row ι where
  a := fun i => exp (s i) / z s
  nn := fun i => (div_pos (exp_pos _) (z_pos _)).le
  mass := by
    simp only [div_eq_mul_inv, ← sum_mul]
    exact mul_inv_cancel₀ (z_pos s).ne'

theorem shift (s : ι → ℝ) (c : ℝ) :
    soft (fun i => s i + c) = soft s := by
  have h : z (fun i => s i + c) = z s * exp c := by
    simp only [z, exp_add, ← sum_mul]
  have he : (fun i => exp (s i + c) / z (fun j => s j + c)) =
      (fun i => exp (s i) / z s) := by
    funext i
    rw [h, exp_add, mul_div_mul_right _ _ (exp_pos _).ne']
  unfold soft
  congr 1

theorem odds_point (s t : ι → ℝ) {D : ℝ} (i j : ι)
    (h : (t i - s i) - (t j - s j) ≤ D) :
    (soft t).a i * (soft s).a j ≤ exp D * ((soft s).a i * (soft t).a j) := by
  change exp (t i) / z t * (exp (s j) / z s) ≤ exp D * (exp (s i) / z s * (exp (t j) / z t))
  rw [div_mul_div_comm, div_mul_div_comm, mul_comm (z s) (z t), ← mul_div_assoc]
  apply div_le_div_of_nonneg_right _ (mul_pos (z_pos t) (z_pos s)).le
  rw [← exp_add, ← exp_add, ← exp_add, exp_le_exp]
  linarith

omit [Nonempty ι] in
theorem odds_event (p q : Row ι) (f : ι → ℝ) {k : ℝ}
    (hf : ∀ i, 0 ≤ f i ∧ f i ≤ 1)
    (h : ∀ i j, q.a i * p.a j ≤ k * (p.a i * q.a j)) :
    avg q f * (1 - avg p f) ≤ k * (avg p f * (1 - avg q f)) := by
  have co (r : Row ι) : 1 - avg r f = avg r (fun i => 1 - f i) := by
    rw [avg_sub, avg_const]
  rw [co p, co q]
  unfold avg
  simp only [sum_mul, mul_sum]
  apply sum_le_sum
  intro i _
  apply sum_le_sum
  intro j _
  have hh := mul_le_mul_of_nonneg_right (h j i)
    (mul_nonneg (hf j).1 (sub_nonneg.mpr (hf i).2))
  convert hh using 1 <;> ring

theorem odds_bound {x y k : ℝ} (hx : 0 ≤ x ∧ x ≤ 1) (hy : 0 ≤ y ∧ y ≤ 1)
    (hk : 1 ≤ k) (h : x * (1-y) ≤ k^2 * (y * (1-x))) :
    x-y ≤ (k-1)/(k+1) := by
  have ht : 4*y*(1-x) ≤ (1-(x-y))^2 := by nlinarith [sq_nonneg (y-(1-x))]
  have hb := mul_le_mul_of_nonneg_left ht (show 0 ≤ k^2-1 by nlinarith)
  have hs : (1+(x-y))^2 ≤ (k*(1-(x-y)))^2 := by linarith
  have hle := (sq_le_sq₀ (by linarith : 0 ≤ 1+(x-y))
    (mul_nonneg (show 0 ≤ k by linarith) (show 0 ≤ 1-(x-y) by linarith))).mp hs
  rw [le_div_iff₀ (by linarith : 0 < k+1)]
  linarith

theorem tanh_quarter (D : ℝ) :
    tanh (D/4) = (exp (D/2)-1)/(exp (D/2)+1) := by
  have he : exp (D/2) = exp (D/4) * exp (D/4) := by
    rw [← exp_add]; congr 1; ring
  rw [tanh_eq_sinh_div_cosh, sinh_eq, cosh_eq, exp_neg, he]
  have h := exp_pos (D/4)
  field_simp

theorem tv_soft (s t : ι → ℝ) {D : ℝ}
    (h : ∀ i j, (t i - s i) - (t j - s j) ≤ D) :
    tv (soft s) (soft t) ≤ tanh (D/4) := by
  have hk : 1 ≤ exp (D/2) := by
    obtain ⟨i⟩ := ‹Nonempty ι›
    rw [one_le_exp_iff]
    linarith [h i i]
  have a := selector_range (soft s) (soft t)
  rw [tv_selector, tanh_quarter]
  apply odds_bound (avg_bounds _ a) (avg_bounds _ a) hk
  have eq : exp (D/2)^2 = exp D := by
    rw [sq, ← exp_add]; congr 1; ring
  rw [eq]
  exact odds_event _ _ _ a (fun i j => odds_point _ _ i j (h i j))

theorem soft_bound (s t v w : ι → ℝ) {D l u : ℝ}
    (hs : ∀ i j, (t i - s i) - (t j - s j) ≤ D)
    (hv : ∀ i, l ≤ w i - v i ∧ w i - v i ≤ u) :
    |mixed (soft s) (soft t) v w| ≤ tanh (D/4) * (u-l) := by
  obtain ⟨i⟩ := ‹Nonempty ι›
  exact (mixed_bound _ _ _ _ hv).trans
    (mul_le_mul_of_nonneg_right (tv_soft s t hs) (sub_nonneg.mpr ((hv i).1.trans (hv i).2)))

def oldScore (i : Bool) : ℝ := if i then 0 else log 3
def newScore (i : Bool) : ℝ := if i then log 3 else 0
def oldV (_ : Bool) : ℝ := 0
def newV (i : Bool) : ℝ := if i then 1 else -1

theorem sharp_fixture :
    (∀ i j, (newScore i - oldScore i) - (newScore j - oldScore j) ≤ 2 * log 3) ∧
    (∀ i, -1 ≤ newV i - oldV i ∧ newV i - oldV i ≤ 1) ∧
    mixed (soft oldScore) (soft newScore) oldV newV = 1 ∧
    tv (soft oldScore) (soft newScore) = 1/2 ∧
    tanh ((2 * log 3) / 4) * ((1:ℝ) - (-1)) = 1 := by
  have hp := log_pos (show (1:ℝ) < 3 by norm_num)
  have he := exp_log (show (0:ℝ) < 3 by norm_num)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro i j
    cases i <;> cases j <;> simp only [newScore, oldScore, Bool.false_eq_true, ↓reduceIte] <;> linarith
  · intro i; cases i <;> norm_num [newV, oldV]
  · norm_num [mixed, soft, z, Fintype.sum_bool, newScore, oldScore, newV, oldV, he]
  · norm_num [tv, soft, z, Fintype.sum_bool, newScore, oldScore, he, abs_of_neg, abs_of_nonneg]
  · rw [tanh_quarter, show 2 * log 3 / 2 = log 3 by ring, he]
    norm_num

def loss (x : ℝ) := log (1 + exp (-x))

theorem loss_antitone : StrictAnti loss := by
  intro a b h
  exact log_lt_log (by positivity) (add_lt_add_left (exp_lt_exp.mpr (neg_lt_neg h)) _)

theorem opposite_losses :
    let u := out 0 (soft oldScore) 0 oldV
    let c := out 0 (soft newScore) 0 newV
    let d := out 0 (soft newScore) (-1) newV
    loss c < loss u ∧ loss u < loss d := by
  have he := exp_log (show (0:ℝ) < 3 by norm_num)
  constructor <;> apply loss_antitone <;>
    norm_num [out, avg, soft, z, Fintype.sum_bool, newScore, oldScore, newV, oldV, he]

end Transport
#print axioms Transport.avg_const
#print axioms Transport.avg_sub
#print axioms Transport.avg_nonneg
#print axioms Transport.avg_bounds
#print axioms Transport.selector_range
#print axioms Transport.tv_selector
#print axioms Transport.tv_nonneg
#print axioms Transport.row_bound
#print axioms Transport.mixed_formula
#print axioms Transport.mixed_out
#print axioms Transport.mixed_intercepts
#print axioms Transport.reciprocal
#print axioms Transport.mixed_bound
#print axioms Transport.mixed_constant
#print axioms Transport.layer_formula
#print axioms Transport.layer_bound
#print axioms Transport.z_pos
#print axioms Transport.shift
#print axioms Transport.odds_point
#print axioms Transport.odds_event
#print axioms Transport.odds_bound
#print axioms Transport.tanh_quarter
#print axioms Transport.tv_soft
#print axioms Transport.soft_bound
#print axioms Transport.sharp_fixture
#print axioms Transport.loss_antitone
#print axioms Transport.opposite_losses
