import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! Each entry is the loss on the same third panel at a fixed seed and
starting rule. False means cohort A, true means B. The first argument
selects the cohort used in passes 1–3, the second selects pass 4. -/
namespace BalancedCoverage
noncomputable section

abbrev Table := Bool → Bool → ℝ

def repeatLoss (L : Table) := (L false false + L true true) / 2
def broadLoss (L : Table) := (L false true + L true false) / 2
def benefit (L : Table) := repeatLoss L - broadLoss L
def switchLast (L : Table) (i : Bool) := L i i - L i (!i)
def switchHistory (L : Table) (i : Bool) := L i i - L (!i) i

theorem explicit_formula (L : Table) :
    benefit L = (L false false + L true true - L false true - L true false) / 2 := by
  unfold benefit repeatLoss broadLoss
  ring

theorem positive_iff (L : Table) :
    0 < benefit L ↔ broadLoss L < repeatLoss L := sub_pos

theorem last_only (L : Table) :
    benefit L = (switchLast L false + switchLast L true) / 2 := by
  rw [explicit_formula]
  simp only [switchLast, Bool.not_false, Bool.not_true]
  ring

theorem history_only (L : Table) :
    benefit L = (switchHistory L false + switchHistory L true) / 2 := by
  rw [explicit_formula]
  simp only [switchHistory, Bool.not_false, Bool.not_true]
  ring

/-- History and final block each appear once on both sides. -/
theorem additive_cancellation (L : Table) (c : ℝ) (h f : Bool → ℝ) :
    benefit (fun i j => L i j + c + h i + f j) = benefit L := by
  rw [explicit_formula, explicit_formula]
  ring

/-- The only surviving term of the saturated 2×2 parametrization. -/
def sign (i : Bool) : ℝ := if i then -1 else 1

theorem interaction (c a b d : ℝ) :
    benefit (fun i j => c + a * sign i + b * sign j + d * sign i * sign j) = 2*d := by
  rw [explicit_formula]
  simp only [sign, Bool.false_eq_true, if_false, if_true]
  ring

/-- Zero benefit exactly characterizes additive tables, without assuming
any rank, monotonicity or training model. -/
theorem zero_iff_additive (L : Table) :
    benefit L = 0 ↔ ∃ h f : Bool → ℝ, ∀ i j, L i j = h i + f j := by
  rw [explicit_formula]
  constructor
  · intro eq
    refine ⟨fun i => L i false, fun j => L false j - L false false, ?_⟩
    intro i j
    cases i <;> cases j <;> dsimp <;> linarith
  · rintro ⟨h,f,hf⟩
    simp only [hf]
    ring

/-- Averaging held works, seeds or sources commutes with the contrast
when the same weights are applied to all four assignments. -/
def blend (x y : Table) (p : ℝ) : Table := fun i j => p*x i j + (1-p)*y i j

theorem linear_blend (x y : Table) (p : ℝ) :
    benefit (blend x y p) = p * benefit x + (1-p) * benefit y := by
  rw [explicit_formula, explicit_formula, explicit_formula]
  unfold blend
  ring

theorem convex_positive (x y : Table) (p : ℝ)
    (hx : 0 < benefit x) (hy : 0 < benefit y) (hp : 0 ≤ p) (hq : p ≤ 1) :
    0 < benefit (blend x y p) := by
  rw [linear_blend]
  rcases lt_or_eq_of_le hp with pos | eq
  · exact add_pos_of_pos_of_nonneg (mul_pos pos hx)
      (mul_nonneg (sub_nonneg.mpr hq) hy.le)
  · rw [← eq]
    simpa using hy

/-- If both measured sources save at least m and all remaining
sources together save at least -b, this suffices for transfer. -/
theorem robust_transfer (tested extra : Table) (p m b : ℝ)
    (ht : m ≤ benefit tested) (he : -b ≤ benefit extra)
    (hp : 0 ≤ p) (hq : p ≤ 1) (hs : p*b < (1-p)*m) :
    0 < benefit (blend extra tested p) := by
  rw [linear_blend]
  linarith [mul_le_mul_of_nonneg_left he hp,
            mul_le_mul_of_nonneg_left ht (sub_nonneg.mpr hq)]

/-- The new direction is orthogonal to the additive terms. Consequently,
a win for broader coverage can coexist with a harmful final-only swap. -/
def asymmetric : Table := fun i j =>
  if i then (if j then 4 else 1) else (if j then 2 else 1)

theorem positive_with_harmful_swap :
    (∀ i j, 0 < asymmetric i j) ∧ benefit asymmetric = 1 ∧
    switchLast asymmetric false = -1 ∧ switchLast asymmetric true = 3 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro i j
    cases i <;> cases j <;> norm_num [asymmetric]
  all_goals norm_num [explicit_formula, switchLast, asymmetric]

/-- A positive loss table with arbitrary real benefit. -/
def arbitrary (d : ℝ) : Table := fun i j =>
  if i = j then 1 + |d| + d else 1 + |d|

theorem arbitrary_positive (d : ℝ) (i j : Bool) : 0 < arbitrary d i j := by
  unfold arbitrary
  split <;> linarith [abs_nonneg d, neg_le_abs d]

theorem arbitrary_value (d : ℝ) : benefit (arbitrary d) = d := by
  rw [explicit_formula]
  norm_num [arbitrary]
  ring

/-- No bound on a new source follows just from two positive outcomes. -/
theorem third_source_unrestricted (a b k : ℝ) (ha : 0 < a) (hb : 0 < b) (hk : 0 < k) :
    ∃ x y z : Table,
      (∀ i j, 0 < x i j ∧ 0 < y i j ∧ 0 < z i j) ∧
      benefit x = a ∧ benefit y = b ∧ benefit z = -k ∧
      0 < benefit x ∧ 0 < benefit y ∧ benefit z < 0 := by
  refine ⟨arbitrary a, arbitrary b, arbitrary (-k), ?_, arbitrary_value a,
    arbitrary_value b, arbitrary_value (-k), ?_⟩
  · exact fun i j => ⟨arbitrary_positive a i j, arbitrary_positive b i j,
        arbitrary_positive (-k) i j⟩
  · simp only [arbitrary_value]
    exact ⟨ha, hb, neg_neg_of_pos hk⟩

/-- Worst-case sensitivity to changing the evaluation panel, conditional on
a uniform bound for the four cell shifts. -/
theorem panel_drift (x y : Table) (r : ℝ)
    (h : ∀ i j, |x i j - y i j| ≤ r) :
    |benefit x - benefit y| ≤ 2*r := by
  rw [explicit_formula, explicit_formula]
  have aa := abs_le.mp (h false false)
  have ab := abs_le.mp (h false true)
  have ba := abs_le.mp (h true false)
  have bb := abs_le.mp (h true true)
  apply abs_le.mpr
  constructor <;> linarith

theorem sharp_panel_drift (r : ℝ) (hr : 0 ≤ r) :
    ∃ x y : Table, (∀ i j, 0 < x i j ∧ 0 < y i j ∧ |x i j - y i j| ≤ r) ∧
    |benefit x - benefit y| = 2*r := by
  refine ⟨(fun i j => if i = j then 1+r else 1),
    (fun i j => if i = j then 1 else 1+r), ?_, ?_⟩
  · intro i j
    by_cases h : i = j <;> simp only [h, if_true, if_false, abs_le] <;>
      exact ⟨by linarith, by linarith, by linarith, by linarith⟩
  · rw [explicit_formula, explicit_formula]
    simp only [Bool.false_eq_true, Bool.true_eq_false, if_false, if_true]
    convert abs_of_nonneg (by linarith : 0 ≤ 2*r) using 2
    ring

#print axioms panel_drift
#print axioms sharp_panel_drift
#print axioms explicit_formula
#print axioms positive_iff
#print axioms last_only
#print axioms history_only
#print axioms additive_cancellation
#print axioms interaction
#print axioms zero_iff_additive
#print axioms linear_blend
#print axioms convex_positive
#print axioms robust_transfer
#print axioms positive_with_harmful_swap
#print axioms arbitrary_positive
#print axioms arbitrary_value
#print axioms third_source_unrestricted

end
end BalancedCoverage
