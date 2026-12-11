import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A frozen hybrid on a common finite domain. Positive gain means lower NLL.
Inputs to each forecast are fixed before an outcome is selected. -/
namespace HybridShift
noncomputable section
open Finset

/-- Each argument is the evaluated probability of the event or of the
target conditional on that event. The inactive side is never needed. -/
theorem parent_gains (hit : Bool) (s t a b : ℝ)
    (hs : 0 < s) (ht : 0 < t) (ha : 0 < a) (hb : 0 < b) :
    let hybrid := s * (if hit then b else a)
    let inside := if hit then Real.log b - Real.log a else 0
    let outside := if hit then 0 else Real.log b - Real.log a
    Real.log hybrid - Real.log (s*a) = inside ∧
    Real.log hybrid - Real.log (t*b) = -(Real.log t - Real.log s + outside) := by
  cases hit <;>
    simp [Real.log_mul hs.ne' ha.ne', Real.log_mul hs.ne' hb.ne',
      Real.log_mul ht.ne' hb.ne']
  ring

variable {ι : Type*} [Fintype ι]

def avg (p f : ι → ℝ) : ℝ := ∑ i, p i * f i
def tv (p q : ι → ℝ) : ℝ := (∑ i, |p i - q i|) / 2

/-- The exact finite margin condition. A is inside and B is binary plus
outside, both in the full-minus-stock log-probability orientation. -/
theorem two_margins (p stock full hybrid A B : ι → ℝ) (m : ℝ)
    (hA : ∀ i, hybrid i - stock i = A i) (hB : ∀ i, hybrid i - full i = -B i) :
    (m ≤ avg p hybrid - avg p stock ∧ m ≤ avg p hybrid - avg p full) ↔
    (m ≤ avg p A ∧ avg p B ≤ -m) := by
  have s : avg p hybrid - avg p stock = avg p A := by
    unfold avg
    rw [← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by rw [← mul_sub, hA]
  have f : avg p hybrid - avg p full = -avg p B := by
    unfold avg
    rw [← sum_sub_distrib, ← sum_neg_distrib]
    exact sum_congr rfl fun i _ => by rw [← mul_sub, hB, mul_neg]
  rw [s,f]
  exact and_congr_right fun _ => by constructor <;> intro _ <;> linarith

/-- Sharp oscillation bound for the loss of expected gain under a change
of law. The proof uses equal total masses and centers at the midrange. -/
theorem tv_lower (p q f : ι → ℝ) (lo hi : ℝ)
    (mass : ∑ i, p i = ∑ i, q i) (bounds : ∀ i, lo ≤ f i ∧ f i ≤ hi) :
    avg p f - (hi-lo)*tv p q ≤ avg q f := by
  have h : ∑ i, ((p i - q i) * (f i - (lo+hi)/2)) ≤
      ∑ i, |p i - q i| * ((hi-lo)/2) := by
    apply sum_le_sum
    intro i _
    by_cases h : 0 ≤ p i - q i
    · rw [abs_of_nonneg h]
      exact mul_le_mul_of_nonneg_left (by linarith [(bounds i).2]) h
    · rw [abs_of_neg (lt_of_not_ge h), neg_mul]
      nlinarith [mul_nonpos_of_nonpos_of_nonneg (le_of_not_ge h) (sub_nonneg.mpr (bounds i).1)]
  simp only [mul_sub (p _ - q _) _ _, sub_mul (p _) (q _) _,
    sum_sub_distrib, ← sum_mul, mass] at h
  unfold avg tv
  linarith

/-- A simultaneous guarantee for the frozen choice. The two component
ranges may differ, and no independence is assumed between their gains. -/
theorem robust_hybrid (p q stock full hybrid A B : ι → ℝ)
    (m a₀ a₁ b₀ b₁ : ℝ) (mass : ∑ i, p i = ∑ i, q i)
    (hA : ∀ i, hybrid i - stock i = A i) (hB : ∀ i, hybrid i - full i = -B i)
    (ra : ∀ i, a₀ ≤ A i ∧ A i ≤ a₁) (rb : ∀ i, b₀ ≤ B i ∧ B i ≤ b₁)
    (ma : m + (a₁-a₀)*tv p q ≤ avg p A)
    (mb : m + (b₁-b₀)*tv p q ≤ -avg p B) :
    m ≤ avg q hybrid - avg q stock ∧ m ≤ avg q hybrid - avg q full := by
  apply (two_margins q stock full hybrid A B m hA hB).mpr
  have reverse : tv q p = tv p q := by
    unfold tv
    congr 1
    exact sum_congr rfl fun i _ => abs_sub_comm _ _
  have upper := tv_lower q p B b₀ b₁ mass.symm rb
  rw [reverse] at upper
  constructor
  · linarith [tv_lower p q A a₀ a₁ mass ra]
  · linarith

/-- The range multiplier is attainable when probability moves from
the higher endpoint to the lower endpoint on a two-outcome law. -/
theorem two_point_sharp (s t lo hi : ℝ) (h : t ≤ s) :
    let p := fun i : Bool => if i then s else 1-s
    let q := fun i : Bool => if i then t else 1-t
    let f := fun i : Bool => if i then hi else lo
    avg p f - (hi-lo)*tv p q = avg q f := by
  simp [avg, tv, abs_of_nonneg (sub_nonneg.mpr h)]
  rw [abs_of_nonpos (sub_nonpos.mpr h)]
  ring

/-- When context weights stay fixed, average the individual change
budgets. This permits a different gain range and TV distance per context. -/
theorem context_tv {κ : Type*} [Fintype κ] (w : κ → ℝ) (p q f : κ → ι → ℝ)
    (lo hi : κ → ℝ) (hw : ∀ k, 0 ≤ w k)
    (mass : ∀ k, ∑ i, p k i = ∑ i, q k i)
    (bounds : ∀ k i, lo k ≤ f k i ∧ f k i ≤ hi k) :
    avg w (fun k => avg (p k) (f k)) -
      avg w (fun k => (hi k - lo k)*tv (p k) (q k)) ≤
    avg w (fun k => avg (q k) (f k)) := by
  unfold avg
  rw [← sum_sub_distrib]
  apply sum_le_sum
  intro k _
  rw [← mul_sub]
  exact mul_le_mul_of_nonneg_left
    (tv_lower (p k) (q k) (f k) (lo k) (hi k) (mass k) (bounds k)) (hw k)

/-- When outside conditionals agree, the hybrid-minus-full margin shifts
exactly with hit frequency at a fixed context. -/
def massGain (stock full r : ℝ) :=
  r * (Real.log stock - Real.log full) +
    (1-r) * (Real.log (1-stock) - Real.log (1-full))

def logOdds (x : ℝ) := Real.log x - Real.log (1-x)

theorem event_shift (stock full r r' : ℝ) :
    massGain stock full r' - massGain stock full r =
      (r'-r) * (logOdds stock - logOdds full) := by
  unfold massGain logOdds
  ring

#print axioms parent_gains
#print axioms two_margins
#print axioms tv_lower
#print axioms robust_hybrid
#print axioms two_point_sharp
#print axioms context_tv
#print axioms event_shift
end
end HybridShift
