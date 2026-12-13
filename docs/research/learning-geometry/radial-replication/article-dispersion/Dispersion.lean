import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
Fix the count and neural probabilities c,n at a single realized target.
Only the donor share a i varies. Use the uniform law over eligible donors.
Expected randomized loss minus the loss of the mean share equals the KL
from uniform donors to donors reweighted by this target's probability.
Randomized loss minus own loss splits into that nonnegative penalty plus
the signed mean-share loss minus own loss. The result concerns exact
averages, not a guaranteed sign for one sampled donor.
-/
namespace Dispersion
noncomputable section
open Finset Real
variable {ι : Type} (S : Finset ι) (f : ι → ℝ)
def u := 1 / (S.card:ℝ)
def avg := ∑ i ∈ S, u S * f i
def tilted (i : ι) := u S * f i / avg S f
def kl := ∑ i ∈ S, u S * log (u S / tilted S f i)
def mix (c n a : ℝ) := (1-a)*c + a*n

variable (hs : S.Nonempty)
include hs
theorem positive : 0 < u S := by
  have hc : 0 < (S.card:ℝ) := by exact_mod_cast card_pos.mpr hs
  exact one_div_pos.mpr hc

theorem uniform : (∑ _i ∈ S, u S) = 1 := by
  have hc : 0 < (S.card:ℝ) := by exact_mod_cast card_pos.mpr hs
  rw [sum_const,nsmul_eq_mul]
  unfold u
  field_simp

theorem linear (c n : ℝ) (a : ι → ℝ) :
    avg S (fun i => mix c n (a i)) = mix c n (avg S a) := by
  calc
    _ = ∑ i ∈ S, (u S*c+(n-c)*(u S*a i)) := by
      unfold avg mix
      exact sum_congr rfl fun _ _ => by ring
    _ = _ := by
      rw [sum_add_distrib,← sum_mul,← mul_sum,uniform S hs]
      unfold avg mix
      ring

variable (hf : ∀ i ∈ S, 0 < f i)
include hf
theorem mean_positive : 0 < avg S f :=
  sum_pos (fun i hi => mul_pos (positive S hs) (hf i hi)) hs

theorem normalized :
    (∀ i ∈ S, 0 < tilted S f i) ∧ ∑ i ∈ S, tilted S f i = 1 := by
  refine ⟨fun i hi => div_pos (mul_pos (positive S hs) (hf i hi)) (mean_positive S f hs hf),?_⟩
  unfold tilted
  simp only [div_eq_mul_inv,← sum_mul]
  exact mul_inv_cancel₀ (mean_positive S f hs hf).ne'

theorem identity :
    avg S (fun i => -log (f i)) - (-log (avg S f)) = kl S f := by
  have hu := positive S hs
  have hm := mean_positive S f hs hf
  symm
  calc
    _ = ∑ i ∈ S, (u S * -log (f i) - u S * -log (avg S f)) := by
      refine sum_congr rfl fun i hi => ?_
      have h := hf i hi
      have hratio : u S / tilted S f i = avg S f / f i := by
        unfold tilted
        field_simp
      rw [hratio,log_div hm.ne' h.ne']
      ring
    _ = _ := by
      rw [sum_sub_distrib,← sum_mul,uniform S hs,one_mul]
      rfl

theorem nonnegative : 0 ≤ kl S f := by
  obtain ⟨ht,unit⟩ := normalized S f hs hf
  calc
    0 = ∑ i ∈ S, (u S - tilted S f i) := by
      rw [sum_sub_distrib,uniform S hs,unit,sub_self]
    _ ≤ _ := by
      refine sum_le_sum fun i hi => ?_
      have h := ht i hi
      have hp := positive S hs
      have b := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos h hp)) hp.le
      rw [log_div h.ne' hp.ne',mul_sub (u S) (tilted S f i/u S),mul_div_cancel₀ _ hp.ne'] at b
      rw [log_div hp.ne' h.ne']
      linarith

omit hf in
theorem attribution {c n : ℝ} (hc : 0 < c) (hn : 0 < n)
    (a : ι → ℝ) (ha : ∀ i ∈ S, 0 ≤ a i ∧ a i ≤ 1)
    (own : ℝ) (ho : 0 ≤ own ∧ own ≤ 1) :
    let p := fun i => mix c n (a i)
    let random := avg S (fun i => -log (p i))
    let pooled := -log (mix c n (avg S a))
    let native := -log (mix c n own)
    0 < mix c n own ∧ 0 ≤ random-pooled ∧ random-pooled = kl S p ∧
      random-native = kl S p + (pooled-native) := by
  have pos (x : ℝ) (h : 0 ≤ x ∧ x ≤ 1) : 0 < mix c n x := by
    rcases h.1.eq_or_lt with he|he
    · subst x
      simpa [mix] using hc
    exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr h.2) hc.le) (mul_pos he hn)
  have hp (i : ι) (hi : i ∈ S) := pos (a i) (ha i hi)
  have he := identity S (fun i => mix c n (a i)) hs hp
  rw [linear S hs c n a] at he
  dsimp only
  refine ⟨pos own ho,he.symm ▸ nonnegative S _ hs hp,he,?_⟩
  linarith

end
end Dispersion
#print axioms Dispersion.positive
#print axioms Dispersion.uniform
#print axioms Dispersion.linear
#print axioms Dispersion.mean_positive
#print axioms Dispersion.normalized
#print axioms Dispersion.identity
#print axioms Dispersion.nonnegative
#print axioms Dispersion.attribution
