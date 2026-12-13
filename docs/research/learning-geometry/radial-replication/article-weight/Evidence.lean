import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
One reset interval, any nonempty finite expert set. p i t is the positive
probability assigned by expert i to the realized target at position t.
The posterior at t uses positions strictly before t. No independence or
stationarity is assumed. Regret is relative to the single best fixed expert
over the interval. With eleven shares, the cost per reset is at most log 11
nats, independent of the article length. This does not imply a gain over
any particular comparator or a bound against a switching oracle.
-/
namespace Evidence
noncomputable section
open Finset Real
variable {ι : Type} (s : Finset ι) (p : ι → ℕ → ℝ)
def mass (i : ι) (n : ℕ) := ∏ t ∈ range n, p i t
def Z (n : ℕ) := ∑ i ∈ s, mass p i n
def weight (n : ℕ) (i : ι) := mass p i n / Z s p n
def predict (n : ℕ) := ∑ i ∈ s, weight s p n i * p i n
def loss (f : ℕ → ℝ) (n : ℕ) := ∑ t ∈ range n, -log (f t)

theorem uniform (i : ι) : weight s p 0 i = 1 / (s.card:ℝ) := by
  simp [weight,Z,mass]

theorem log_product (f : ℕ → ℝ) (hf : ∀ t, 0 < f t) (n : ℕ) :
    loss f n = -log (∏ t ∈ range n, f t) := by
  unfold loss
  induction n with
  | zero => simp
  | succ n ih =>
    have h : 0 < ∏ t ∈ range n, f t := prod_pos fun t _ => hf t
    rw [sum_range_succ, prod_range_succ, ih,log_mul h.ne' (hf n).ne']
    ring

variable (hs : s.Nonempty) (hp : ∀ i ∈ s, ∀ t, 0 < p i t)
include hs hp
theorem positive (n : ℕ) : 0 < Z s p n :=
  sum_pos (fun i hi => prod_pos (fun t _ => hp i hi t)) hs

theorem normalized (n : ℕ) : ∑ i ∈ s, weight s p n i = 1 := by
  unfold weight
  simp only [div_eq_mul_inv,← sum_mul]
  exact mul_inv_cancel₀ (positive s p hs hp n).ne'

theorem share (n : ℕ) (c u : ℝ) (a : ι → ℝ)
    (h : ∀ i ∈ s, p i n = c*(1-a i)+u*a i) :
    let m := ∑ i ∈ s, weight s p n i * a i
    predict s p n = c*(1-m)+u*m := by
  calc
    _ = ∑ i ∈ s, (weight s p n i*c + (u-c)*(weight s p n i*a i)) := by
      refine sum_congr rfl fun i hi => ?_
      rw [h i hi]
      ring
    _ = _ := by
      rw [sum_add_distrib,← sum_mul,← mul_sum,normalized s p hs hp]
      ring

omit hs hp in
theorem step (n : ℕ) : predict s p n = Z s p (n+1) / Z s p n := by
  unfold predict weight
  rw [div_eq_mul_inv,show Z s p (n+1) = ∑ i ∈ s, mass p i (n+1) from rfl,sum_mul]
  refine sum_congr rfl fun i hi => ?_
  unfold mass
  rw [prod_range_succ,div_eq_mul_inv]
  ring

theorem telescope (n : ℕ) :
    ∏ t ∈ range n, predict s p t = Z s p n / (s.card:ℝ) := by
  have hc : 0 < (s.card:ℝ) := by exact_mod_cast card_pos.mpr hs
  induction n with
  | zero =>
    rw [prod_range_zero]
    have h : Z s p 0 = (s.card:ℝ) := by simp [Z,mass]
    rw [h,div_self hc.ne']
  | succ n ih =>
    have hn := positive s p hs hp n
    rw [prod_range_succ, ih,step]
    field_simp

theorem identity (n : ℕ) :
    loss (predict s p) n = log (s.card:ℝ) - log (Z s p n) := by
  have hc : 0 < (s.card:ℝ) := by exact_mod_cast card_pos.mpr hs
  have hm (t : ℕ) : 0 < predict s p t := by
    rw [step]
    exact div_pos (positive s p hs hp _) (positive s p hs hp _)
  rw [log_product _ hm,telescope s p hs hp,log_div (positive s p hs hp n).ne' hc.ne']
  ring

theorem regret (n : ℕ) (i : ι) (hi : i ∈ s) :
    loss (predict s p) n ≤ loss (p i) n + log (s.card:ℝ) := by
  have hm (j : ι) (hj : j ∈ s) : 0 < mass p j n := prod_pos fun t _ => hp j hj t
  have h : mass p i n ≤ Z s p n := single_le_sum (fun j hj => (hm j hj).le) hi
  rw [identity s p hs hp,log_product _ (hp i hi)]
  change _ ≤ -log (mass p i n) + _
  linarith [Real.log_le_log (hm i hi) h]

theorem oracle (n : ℕ) (i : ι) (hi : i ∈ s)
    (best : ∀ j ∈ s, mass p j n ≤ mass p i n) :
    0 ≤ loss (predict s p) n - loss (p i) n ∧
    loss (predict s p) n - loss (p i) n ≤ log (s.card:ℝ) := by
  have hc : 0 < (s.card:ℝ) := by exact_mod_cast card_pos.mpr hs
  have hm : 0 < mass p i n := prod_pos fun t _ => hp i hi t
  have h : Z s p n ≤ (s.card:ℝ) * mass p i n := by
    calc
      _ ≤ ∑ _j ∈ s, mass p i n := sum_le_sum best
      _ = _ := by rw [sum_const,nsmul_eq_mul]
  have hl := Real.log_le_log (positive s p hs hp n) h
  rw [log_mul hc.ne' hm.ne'] at hl
  refine ⟨?_,by linarith [regret s p hs hp n i hi]⟩
  rw [identity s p hs hp,log_product _ (hp i hi)]
  change 0 ≤ _ - -log (mass p i n)
  linarith

end
end Evidence
#print axioms Evidence.uniform
#print axioms Evidence.log_product
#print axioms Evidence.positive
#print axioms Evidence.normalized
#print axioms Evidence.share
#print axioms Evidence.step
#print axioms Evidence.telescope
#print axioms Evidence.identity
#print axioms Evidence.regret
#print axioms Evidence.oracle
