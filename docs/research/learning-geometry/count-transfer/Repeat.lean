import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace RepeatLaw
open Real Finset
noncomputable section
variable {ι : Type*}

def table (c u : ι → ℝ) (n t : ℝ) (i : ι) := (c i + t * u i) / (n+t)

def conditional (s : Finset ι) (f : ι → ℝ) (y : ι) := f y / ∑ i ∈ s, f i

def law (a b C U t : ℝ) := (a + t*b) / (C + t*U)

theorem cancelRow (s : Finset ι) (c u : ι → ℝ) {n t : ℝ} (hn : n+t ≠ 0) (y : ι) :
    conditional s (table c u n t) y =
      law (c y) (u y) (∑ i ∈ s, c i) (∑ i ∈ s, u i) t := by
  unfold conditional table law
  simp_rw [div_eq_mul_inv]
  rw [← sum_mul, sum_add_distrib, ← mul_sum]
  simp only [mul_inv_rev, inv_inv]
  field_simp

theorem frozen (s : Finset ι) {c d : ι → ℝ} (u : ι → ℝ)
    {n n' t : ℝ} (hn : n+t ≠ 0) (hn' : n'+t ≠ 0)
    (he : ∀ i ∈ s, c i = d i) {y : ι} (hy : y ∈ s) :
    conditional s (table c u n t) y = conditional s (table d u n' t) y := by
  rw [cancelRow s c u hn, cancelRow s d u hn', he _ hy, sum_congr rfl he]

theorem diagonal (s : Finset ι) (c u : ι → ℝ) [DecidableEq ι]
    {n n' t : ℝ} (hn : n+t ≠ 0) (hn' : n'+t ≠ 0)
    {x y : ι} (hx : x ∉ s) (hy : y ∈ s) :
    conditional s (table c u n t) y =
      conditional s (table (fun i => if i = x then 0 else c i) u n' t) y := by
  apply frozen s u hn hn' _ hy
  intro i hi
  exact (if_neg (show i ≠ x from fun h => hx (h ▸ hi))).symm

theorem denominator {C U t : ℝ} (hc : 0 ≤ C) (hu : 0 < U) (ht : 0 < t) :
    0 < C + t*U := add_pos_of_nonneg_of_pos hc (mul_pos ht hu)

theorem delta {C U t t' : ℝ} (hc : 0 ≤ C) (hu : 0 < U)
    (ht : 0 < t) (ht' : 0 < t') (a b : ℝ) :
    law a b C U t' - law a b C U t =
      ((t - t') * (a*U - b*C)) / ((C + t'*U)*(C+t*U)) := by
  have h := (denominator hc hu ht).ne'
  have h' := (denominator hc hu ht').ne'
  unfold law
  field_simp
  ring

theorem typeDrop {a b C U t t' : ℝ} (hc : 0 ≤ C) (hu : 0 < U)
    (ht' : 0 < t') (hd : t' < t) :
    law a b C U t < law a b C U t' ↔ b*C < a*U := by
  have ht := ht'.trans hd
  rw [← sub_pos, delta hc hu ht ht', div_pos_iff_of_pos_right
    (mul_pos (denominator hc hu ht') (denominator hc hu ht)),
    mul_pos_iff_of_pos_left (sub_pos.mpr hd), sub_pos]

theorem ratioTest {a b C U t t' : ℝ} (hc : 0 < C) (hu : 0 < U)
    (ht' : 0 < t') (hd : t' < t) :
    law a b C U t < law a b C U t' ↔ b/U < a/C := by
  rw [typeDrop hc.le hu ht' hd, div_lt_div_iff₀ hu hc]

theorem unseen {U t : ℝ} (hu : 0 < U) (ht : 0 < t) (b : ℝ) :
    law 0 b 0 U t = b/U := by
  unfold law
  field_simp
  ring

theorem rescale (a b C U t k : ℝ) :
    law a (k*b) C (k*U) t = law a b C U (t*k) := by
  unfold law
  rw [mul_assoc t k b, mul_assoc t k U]

theorem effectiveDrop {D R t t' : ℝ} (hR : R < D) :
    t' * (D/(D-R)) < t ↔ t*R < (t-t')*D := by
  rw [← mul_div_assoc, div_lt_iff₀ (sub_pos.mpr hR)]
  constructor <;> intro h <;> nlinarith

theorem mixedOrder {p q q' : ℝ} :
    (7/8)*p + (1/8)*q < (7/8)*p + (1/8)*q' ↔ q < q' := by
  constructor <;> intro h <;> linarith

theorem gainOrder {p q q' : ℝ} (hp : 0 < p) (hq : 0 ≤ q) (hq' : 0 ≤ q') :
    log (((7/8)*p + (1/8)*q) / p) < log (((7/8)*p + (1/8)*q') / p) ↔ q < q' := by
  rw [log_lt_log_iff (div_pos (by linarith) hp) (div_pos (by linarith) hp),
    div_lt_div_iff_of_pos_right hp, mixedOrder]

theorem updatePrior {D R : ℝ} (hD : 0 < D) (hR : R < D) (b : ℝ) :
    b/(D-R) = D/(D-R) * (b/D) := by
  have h := (sub_pos.mpr hR).ne'
  field_simp

theorem ablation32 {t : ℝ} :
    t < (t-1) * (615423/(615423-67863)) ↔ 615423 < 67863*t := by
  constructor <;> intro h <;> linarith


theorem reverse32 {a b C U : ℝ} (hc : 0 < C) (hu : 0 < U) :
    (law a b C U 846 < law a b C U 845 ↔ b / U < a / C) ∧
    (law a b C U 846 < law a ((615423 / 547560) * b) C ((615423 / 547560) * U) 845 ↔
      a / C < b / U) := by
  constructor
  · exact ratioTest hc hu (by norm_num) (by norm_num)
  · rw [rescale]
    have ht : (846 : ℝ) < 845 * (615423 / 547560) := by norm_num
    rw [← sub_pos, delta hc.le hu (by norm_num) (by norm_num),
      div_pos_iff_of_pos_right (mul_pos (denominator hc.le hu (by norm_num))
        (denominator hc.le hu (by norm_num))), div_lt_div_iff₀ hc hu]
    constructor
    · intro h
      by_contra! he
      exact (not_lt_of_ge (mul_nonpos_of_nonpos_of_nonneg
        (sub_nonpos.mpr ht.le) (sub_nonneg.mpr he))) h
    · intro h
      exact mul_pos_of_neg_of_neg (sub_neg.mpr ht) (sub_neg.mpr h)

end
end RepeatLaw
#print axioms RepeatLaw.cancelRow
#print axioms RepeatLaw.frozen
#print axioms RepeatLaw.diagonal
#print axioms RepeatLaw.denominator
#print axioms RepeatLaw.delta
#print axioms RepeatLaw.typeDrop
#print axioms RepeatLaw.ratioTest
#print axioms RepeatLaw.unseen
#print axioms RepeatLaw.rescale
#print axioms RepeatLaw.effectiveDrop
#print axioms RepeatLaw.mixedOrder
#print axioms RepeatLaw.gainOrder
#print axioms RepeatLaw.updatePrior
#print axioms RepeatLaw.ablation32
#print axioms RepeatLaw.reverse32
