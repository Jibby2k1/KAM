import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
open Finset Real Topology Filter

/-!
For a fixed finite panel, r i is candidate probability divided by baseline
probability minus one. F is mean log saving in nats. The tangent at any b
bounds the whole interval, even when b is not optimal. All inequalities
concern exact real inputs. Evaluating one in floating point may require an
additional rounding allowance. No population or transfer claim is implied.
-/
namespace Tangent
noncomputable section
open Set
variable {ι : Type}
structure Panel (ι : Type) where
  S : Finset ι
  nonempty : S.Nonempty
  r : ι → ℝ
  lower : ∀ i ∈ S, -1 < r i

variable (P : Panel ι)
def F (a : ℝ) := (∑ i ∈ P.S, log (1+a*P.r i)) / P.S.card
def g (a : ℝ) := (∑ i ∈ P.S, P.r i / (1+a*P.r i)) / P.S.card
def valid (a : ℝ) := ∀ i ∈ P.S, 0 < 1+a*P.r i
def slack (b : ℝ) := max (-b*g P b) ((1-b)*g P b)

theorem positive {a : ℝ} (ha : a ∈ Icc (0:ℝ) 1) : valid P a := by
  intro i hi
  rcases ha.1.eq_or_lt with h|h
  · rw [← h];norm_num
  nlinarith [ha.2,mul_lt_mul_of_pos_left (P.lower i hi) h]

theorem scalar {a b r : ℝ} (ha : 0 < 1+a*r) (hb : 0 < 1+b*r) :
    log (1+a*r) - log (1+b*r) ≤ (a-b)*(r/(1+b*r)) := by
  have h := log_le_sub_one_of_pos (div_pos ha hb)
  rw [log_div ha.ne' hb.ne'] at h
  apply h.trans_eq
  apply mul_right_cancel₀ hb.ne'
  rw [sub_mul,div_mul_cancel₀ _ hb.ne',mul_assoc (a-b),div_mul_cancel₀ _ hb.ne']
  ring

theorem line {a b : ℝ} (ha : valid P a) (hb : valid P b) :
    F P a - F P b ≤ (a-b)*g P b := by
  have h := sum_le_sum (s:=P.S) fun i hi => scalar (ha i hi) (hb i hi)
  rw [sum_sub_distrib,← mul_sum] at h
  unfold F g
  rw [← sub_div,← mul_div_assoc]
  exact div_le_div_of_nonneg_right h (by positivity)

theorem certificate {a b : ℝ} (ha : a ∈ Icc (0:ℝ) 1) (hb : b ∈ Icc (0:ℝ) 1) :
    F P a ≤ F P b + max (-b*g P b) ((1-b)*g P b) := by
  have h := line P (positive P ha) (positive P hb)
  apply sub_le_iff_le_add'.mp
  apply h.trans
  rcases le_total 0 (g P b) with hg|hg
  · exact (mul_le_mul_of_nonneg_right (show a-b ≤ 1-b by linarith [ha.2]) hg).trans (le_max_right _ _)
  · exact (mul_le_mul_of_nonpos_right (show -b ≤ a-b by linarith [ha.1]) hg).trans (le_max_left _ _)

theorem maximum {b : ℝ} (hb : b ∈ Icc (0:ℝ) 1) :
    ∃ x ∈ Icc (0:ℝ) 1, IsMaxOn (F P) (Icc 0 1) x ∧
      0 ≤ F P x - F P b ∧ F P x - F P b ≤ slack P b := by
  have hc : ContinuousOn (F P) (Icc 0 1) := by
    unfold F
    apply ContinuousOn.div_const
    apply continuousOn_finset_sum
    intro i hi
    exact (continuousOn_const.add (continuousOn_id.mul continuousOn_const)).log
      (fun a ha => (positive P ha i hi).ne')
  obtain ⟨x,hx,hm⟩ := isCompact_Icc.exists_isMaxOn ⟨b,hb⟩ hc
  exact ⟨x,hx,hm,sub_nonneg.mpr (hm hb),by unfold slack;linarith [certificate P hx hb]⟩

theorem slope {b : ℝ} (hb : b ∈ Icc (0:ℝ) 1) :
    Tendsto (fun a => (F P a - F P b)/(a-b)) (𝓝[≠] b) (𝓝 (g P b)) := by
  have tv := positive P hb
  have ht : Tendsto (fun a : ℝ => a) (𝓝[≠] b) (𝓝 b) :=
    tendsto_id.mono_left nhdsWithin_le_nhds
  have hlin (i : ι) :
      Tendsto (fun a => 1+a*P.r i) (𝓝[≠] b) (𝓝 (1+b*P.r i)) :=
    tendsto_const_nhds.add (ht.mul tendsto_const_nhds)
  have hg : Tendsto (g P) (𝓝[≠] b) (𝓝 (g P b)) := by
    unfold g
    apply Tendsto.div_const
    apply tendsto_finset_sum
    exact fun i hi => tendsto_const_nhds.div (hlin i) (tv i hi).ne'
  have good : ∀ᶠ a in 𝓝[≠] b, valid P a :=
    (eventually_all_finset P.S).mpr fun i hi => (hlin i).eventually (lt_mem_nhds (tv i hi))
  have bounds : ∀ᶠ a in 𝓝[≠] b,
      min (g P a) (g P b) ≤ (F P a-F P b)/(a-b) ∧
      (F P a-F P b)/(a-b) ≤ max (g P a) (g P b) := by
    filter_upwards [good,self_mem_nhdsWithin] with a ha hne
    have up := line P ha tv
    have lo := line P tv ha
    rcases lt_or_gt_of_ne (show a ≠ b from hne) with h|h
    · have hn := sub_neg.mpr h
      exact ⟨(min_le_right _ _).trans ((le_div_iff_of_neg hn).mpr (by linarith)),
        ((div_le_iff_of_neg hn).mpr (by linarith : g P a*(a-b) ≤ F P a-F P b)).trans (le_max_left _ _)⟩
    · have hp := sub_pos.mpr h
      exact ⟨(min_le_left _ _).trans ((le_div_iff₀ hp).mpr (by linarith)),
        ((div_le_iff₀ hp).mpr (by linarith : F P a-F P b ≤ g P b*(a-b))).trans (le_max_right _ _)⟩
  have hconst : Tendsto (fun _ : ℝ => g P b) (𝓝[≠] b) (𝓝 (g P b)) := tendsto_const_nhds
  have low := hg.min hconst
  have high := hg.max hconst
  rw [min_self] at low
  rw [max_self] at high
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' low high
    (bounds.mono fun _ h => h.1) (bounds.mono fun _ h => h.2)
end
end Tangent
#print axioms Tangent.positive
#print axioms Tangent.scalar
#print axioms Tangent.line
#print axioms Tangent.certificate
#print axioms Tangent.maximum
#print axioms Tangent.slope
