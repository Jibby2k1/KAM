import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A softmax outcome interaction can arise from additive class logits. -/

namespace KAM.AdditiveLogitInteraction

open scoped BigOperators

noncomputable def partition {ι : Type*} [Fintype ι] (x : ι → ℝ) : ℝ :=
  ∑ j, Real.exp (x j)

noncomputable def nll {ι : Type*} [Fintype ι] (x : ι → ℝ) (gold : ι) : ℝ :=
  Real.log (partition x) - x gold

noncomputable def mean {ι : Type*} [Fintype ι] (x f : ι → ℝ) : ℝ :=
  ∑ j, (Real.exp (x j) / partition x) * f j

noncomputable def covariance {ι : Type*} [Fintype ι] (x f g : ι → ℝ) : ℝ :=
  mean x (fun j => f j * g j) - mean x f * mean x g

noncomputable def lossInteraction {ι : Type*} [Fintype ι]
    (x a b : ι → ℝ) (gold : ι) : ℝ :=
  nll (x + a) gold + nll (x + b) gold - nll x gold - nll (x + a + b) gold

def StrictWinner {ι : Type*} (x : ι → ℝ) (gold : ι) : Prop :=
  ∀ j, j ≠ gold → x j < x gold

noncomputable def strictAccuracy {ι : Type*} (x : ι → ℝ) (gold : ι) : ℝ := by
  classical
  exact if StrictWinner x gold then 1 else 0

noncomputable def hardInteraction {ι : Type*} (x a b : ι → ℝ) (gold : ι) : ℝ :=
  strictAccuracy (x + a + b) gold - strictAccuracy (x + a) gold -
    strictAccuracy (x + b) gold + strictAccuracy x gold

theorem partition_positive {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ) :
    0 < partition x := by
  exact Finset.sum_pos (fun j _ => Real.exp_pos (x j)) Finset.univ_nonempty

theorem normalized_baseline_mass {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ) :
    mean x (fun _ => 1) = 1 := by
  simp only [mean, mul_one, ← Finset.sum_div]
  exact div_self (ne_of_gt (partition_positive x))

private theorem mean_positive {ι : Type*} [Fintype ι] [Nonempty ι]
    (x f : ι → ℝ) (hf : ∀ j, 0 < f j) : 0 < mean x f := by
  exact Finset.sum_pos (fun j _ => mul_pos (div_pos (Real.exp_pos _) (partition_positive x)) (hf j))
    Finset.univ_nonempty

theorem shift_partition_by_baseline_mean {ι : Type*} [Fintype ι] [Nonempty ι]
    (x a : ι → ℝ) :
    partition (x + a) = partition x * mean x (fun j => Real.exp (a j)) := by
  unfold mean
  rw [Finset.mul_sum]
  unfold partition
  apply Finset.sum_congr rfl
  intro j _
  rw [Pi.add_apply, Real.exp_add]
  have hz : (∑ j, Real.exp (x j)) ≠ 0 := ne_of_gt (partition_positive x)
  field_simp

theorem gold_cancels_in_loss_interaction {ι : Type*} [Fintype ι]
    (x a b : ι → ℝ) (gold : ι) :
    lossInteraction x a b gold = Real.log (partition (x + a)) + Real.log (partition (x + b)) -
      Real.log (partition x) - Real.log (partition (x + a + b)) := by
  simp only [lossInteraction, nll, Pi.add_apply]
  ring


private theorem joint_shift_partition {ι : Type*} [Fintype ι] [Nonempty ι] (x a b : ι → ℝ) :
    partition (x + a + b) = partition x * mean x (fun j => Real.exp (a j) * Real.exp (b j)) := by
  rw [add_assoc, shift_partition_by_baseline_mean]
  simp only [Pi.add_apply, Real.exp_add]

theorem loss_interaction_log_ratio {ι : Type*} [Fintype ι] [Nonempty ι]
    (x a b : ι → ℝ) (gold : ι) :
    lossInteraction x a b gold = Real.log
      (mean x (fun j => Real.exp (a j)) * mean x (fun j => Real.exp (b j)) /
        mean x (fun j => Real.exp (a j) * Real.exp (b j))) := by
  have hz := ne_of_gt (partition_positive x)
  have ha := ne_of_gt (mean_positive x (fun j => Real.exp (a j)) (fun j => Real.exp_pos _))
  have hb := ne_of_gt (mean_positive x (fun j => Real.exp (b j)) (fun j => Real.exp_pos _))
  have hab := ne_of_gt (mean_positive x (fun j => Real.exp (a j) * Real.exp (b j))
    (fun j => mul_pos (Real.exp_pos _) (Real.exp_pos _)))
  rw [gold_cancels_in_loss_interaction, joint_shift_partition,
    shift_partition_by_baseline_mean x a, shift_partition_by_baseline_mean x b,
    Real.log_mul hz ha, Real.log_mul hz hb, Real.log_mul hz hab,
    Real.log_div (mul_ne_zero ha hb) hab, Real.log_mul ha hb]
  ring

theorem positive_loss_interaction_iff_negative_covariance {ι : Type*} [Fintype ι] [Nonempty ι]
    (x a b : ι → ℝ) (gold : ι) :
    0 < lossInteraction x a b gold ↔
      covariance x (fun j => Real.exp (a j)) (fun j => Real.exp (b j)) < 0 := by
  have hp := mean_positive x (fun j => Real.exp (a j) * Real.exp (b j))
    (fun j => mul_pos (Real.exp_pos _) (Real.exp_pos _))
  have ha := mean_positive x (fun j => Real.exp (a j)) (fun j => Real.exp_pos _)
  have hb := mean_positive x (fun j => Real.exp (b j)) (fun j => Real.exp_pos _)
  rw [loss_interaction_log_ratio, Real.log_pos_iff (div_nonneg (mul_nonneg ha.le hb.le) hp.le),
    lt_div_iff₀ hp, one_mul, covariance, sub_neg]

theorem negative_loss_interaction_iff_positive_covariance {ι : Type*} [Fintype ι] [Nonempty ι]
    (x a b : ι → ℝ) (gold : ι) :
    lossInteraction x a b gold < 0 ↔
      0 < covariance x (fun j => Real.exp (a j)) (fun j => Real.exp (b j)) := by
  have hp := mean_positive x (fun j => Real.exp (a j) * Real.exp (b j))
    (fun j => mul_pos (Real.exp_pos _) (Real.exp_pos _))
  have ha := mean_positive x (fun j => Real.exp (a j)) (fun j => Real.exp_pos _)
  have hb := mean_positive x (fun j => Real.exp (b j)) (fun j => Real.exp_pos _)
  rw [loss_interaction_log_ratio, Real.log_neg_iff (div_pos (mul_pos ha hb) hp),
    div_lt_iff₀ hp, one_mul, covariance, sub_pos]

theorem zero_loss_interaction_iff_zero_covariance {ι : Type*} [Fintype ι] [Nonempty ι]
    (x a b : ι → ℝ) (gold : ι) :
    lossInteraction x a b gold = 0 ↔
      covariance x (fun j => Real.exp (a j)) (fun j => Real.exp (b j)) = 0 := by
  have p := positive_loss_interaction_iff_negative_covariance x a b gold
  have n := negative_loss_interaction_iff_positive_covariance x a b gold
  constructor
  · intro hi
    apply le_antisymm
    · exact le_of_not_gt (fun h => (n.mpr h).ne hi)
    · exact le_of_not_gt (fun h => (p.mpr h).ne' hi)
  · intro hcov
    apply le_antisymm
    · exact le_of_not_gt (fun h => (p.mp h).ne hcov)
    · exact le_of_not_gt (fun h => (n.mp h).ne' hcov)


private theorem mean_add {ι : Type*} [Fintype ι] (x f g : ι → ℝ) :
    mean x (f + g) = mean x f + mean x g := by
  simp only [mean, Pi.add_apply, mul_add, Finset.sum_add_distrib]

private theorem mean_sub {ι : Type*} [Fintype ι] (x f g : ι → ℝ) :
    mean x (f - g) = mean x f - mean x g := by
  simp only [mean, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]

theorem disjoint_suppression_covariance {ι : Type*} [Fintype ι] [Nonempty ι]
    (x u v : ι → ℝ) (disjoint : ∀ j, u j * v j = 0) :
    covariance x (1 - u) (1 - v) = -(mean x u * mean x v) := by
  have pointwise : (fun j => (1 - u) j * (1 - v) j) = 1 - (u + v) := by
    funext j
    simp only [Pi.sub_apply, Pi.add_apply, Pi.one_apply]
    nlinarith [disjoint j]
  rw [covariance, pointwise, mean_sub, mean_sub, mean_sub, mean_add]
  change mean x (fun _ => 1) - (mean x u + mean x v) -
    (mean x (fun _ => 1) - mean x u) * (mean x (fun _ => 1) - mean x v) = _
  rw [normalized_baseline_mass]
  ring

theorem disjoint_nontrivial_logit_suppressions_give_positive_nll_interaction
    {ι : Type*} [Fintype ι] [Nonempty ι] (x a b : ι → ℝ) (gold : ι)
    (disjoint : ∀ j, (1 - Real.exp (a j)) * (1 - Real.exp (b j)) = 0)
    (ha : 0 < mean x (fun j => 1 - Real.exp (a j)))
    (hb : 0 < mean x (fun j => 1 - Real.exp (b j))) :
    0 < lossInteraction x a b gold := by
  apply (positive_loss_interaction_iff_negative_covariance x a b gold).2
  let u : ι → ℝ := fun j => 1 - Real.exp (a j)
  let v : ι → ℝ := fun j => 1 - Real.exp (b j)
  have eu : (fun j => Real.exp (a j)) = 1 - u := by ext j; simp [u]
  have ev : (fun j => Real.exp (b j)) = 1 - v := by ext j; simp [v]
  rw [eu, ev, disjoint_suppression_covariance x u v disjoint]
  exact neg_neg_of_pos (mul_pos ha hb)


private noncomputable def witnessBase (w : ℝ) : Fin 3 → ℝ :=
  ![Real.log w, Real.log 3, Real.log 3]

private noncomputable def witnessA : Fin 3 → ℝ := ![0, -Real.log 3, 0]
private noncomputable def witnessB : Fin 3 → ℝ := ![0, 0, -Real.log 3]

private theorem witness_cue_multipliers :
    (∀ j, Real.exp (witnessA j) = (![1, 1 / 3, 1] : Fin 3 → ℝ) j) ∧
    (∀ j, Real.exp (witnessB j) = (![1, 1, 1 / 3] : Fin 3 → ℝ) j) := by
  constructor <;> intro j <;> fin_cases j <;>
    norm_num [witnessA, witnessB, Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 3)]

private theorem witness_partitions {w : ℝ} (hw : 0 < w) :
    partition (witnessBase w) = w + 6 ∧
    partition (witnessBase w + witnessA) = w + 4 ∧
    partition (witnessBase w + witnessB) = w + 4 ∧
    partition (witnessBase w + witnessA + witnessB) = w + 2 := by
  norm_num [partition, Fin.sum_univ_three, witnessBase, witnessA, witnessB, Pi.add_apply, Real.exp_add,
    Real.exp_neg, Real.exp_log hw, Real.exp_log (by norm_num : (0 : ℝ) < 3),
    Matrix.cons_val_two, Matrix.vecHead, Matrix.vecTail]
  repeat' apply And.intro
  all_goals ring

private theorem witness_loss {w : ℝ} (hw : 0 < w) :
    lossInteraction (witnessBase w) witnessA witnessB 0 =
      Real.log ((w + 4) ^ 2 / ((w + 6) * (w + 2))) := by
  obtain ⟨h0, ha, hb, hab⟩ := witness_partitions hw
  rw [gold_cancels_in_loss_interaction, h0, ha, hb, hab,
    Real.log_div (by positivity) (by positivity), Real.log_pow, Real.log_mul (by positivity) (by positivity)]
  ring

theorem three_class_positive_nll_witness :
    ∃ x a b : Fin 3 → ℝ,
      (∀ j, Real.exp (x j) = (![1, 3, 3] : Fin 3 → ℝ) j) ∧
      (∀ j, Real.exp (a j) = (![1, 1 / 3, 1] : Fin 3 → ℝ) j) ∧
      (∀ j, Real.exp (b j) = (![1, 1, 1 / 3] : Fin 3 → ℝ) j) ∧
      lossInteraction x a b 0 = Real.log (25 / 21) ∧ 0 < lossInteraction x a b 0 := by
  obtain ⟨ea, eb⟩ := witness_cue_multipliers
  refine ⟨witnessBase 1, witnessA, witnessB, ?_, ea, eb, ?_, ?_⟩
  · intro j
    fin_cases j <;> norm_num [witnessBase, Real.exp_log (by norm_num : (0 : ℝ) < 3)]
  · rw [witness_loss (by norm_num : (0 : ℝ) < 1)]
    norm_num
  · rw [witness_loss (by norm_num : (0 : ℝ) < 1)]
    exact Real.log_pos (by norm_num)

private theorem strict_winner_exp {ι : Type*} (x : ι → ℝ) (gold : ι) :
    StrictWinner x gold ↔ ∀ j, j ≠ gold → Real.exp (x j) < Real.exp (x gold) := by
  simp only [StrictWinner, Real.exp_lt_exp]

private theorem witness_winners :
    ¬ StrictWinner (witnessBase 2) 0 ∧
    ¬ StrictWinner (witnessBase 2 + witnessA) 0 ∧
    ¬ StrictWinner (witnessBase 2 + witnessB) 0 ∧
    StrictWinner (witnessBase 2 + witnessA + witnessB) 0 := by
  have h2 : 0 < (2 : ℝ) := by norm_num
  have h3 : 0 < (3 : ℝ) := by norm_num
  simp only [strict_winner_exp]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h
    have rejected := h 1 (by decide)
    norm_num [witnessBase, Real.exp_log h2, Real.exp_log h3] at rejected
  · intro h
    have rejected := h 2 (by decide)
    norm_num [witnessBase, witnessA, Pi.add_apply, Real.exp_add, Real.exp_log h2, Real.exp_log h3,
      Matrix.cons_val_two, Matrix.vecHead, Matrix.vecTail] at rejected
  · intro h
    have rejected := h 1 (by decide)
    norm_num [witnessBase, witnessB, Pi.add_apply, Real.exp_add, Real.exp_log h2, Real.exp_log h3] at rejected
  · intro j hj
    fin_cases j
    · exact (hj rfl).elim
    · norm_num [witnessBase, witnessA, witnessB, Pi.add_apply, Real.exp_add, Real.exp_neg, Real.exp_log h2,
        Real.exp_log h3]
    · norm_num [witnessBase, witnessA, witnessB, Pi.add_apply, Real.exp_add, Real.exp_neg, Real.exp_log h2,
        Real.exp_log h3]

theorem three_class_positive_loss_and_joint_only_accuracy_witness :
    ∃ x a b : Fin 3 → ℝ,
      (∀ j, Real.exp (x j) = (![2, 3, 3] : Fin 3 → ℝ) j) ∧
      (∀ j, Real.exp (a j) = (![1, 1 / 3, 1] : Fin 3 → ℝ) j) ∧
      (∀ j, Real.exp (b j) = (![1, 1, 1 / 3] : Fin 3 → ℝ) j) ∧
      ¬ StrictWinner x 0 ∧ ¬ StrictWinner (x + a) 0 ∧ ¬ StrictWinner (x + b) 0 ∧
      StrictWinner (x + a + b) 0 ∧ hardInteraction x a b 0 = 1 ∧
      lossInteraction x a b 0 = Real.log (9 / 8) ∧ 0 < lossInteraction x a b 0 := by
  obtain ⟨h0, ha, hb, hab⟩ := witness_winners
  obtain ⟨ea, eb⟩ := witness_cue_multipliers
  refine ⟨witnessBase 2, witnessA, witnessB, ?_, ea, eb, h0, ha, hb, hab, ?_, ?_, ?_⟩
  · intro j
    fin_cases j <;> norm_num [witnessBase, Real.exp_log (by norm_num : (0 : ℝ) < 2),
      Real.exp_log (by norm_num : (0 : ℝ) < 3)]
  · norm_num [hardInteraction, strictAccuracy, h0, ha, hb, hab]
  · rw [witness_loss (by norm_num : (0 : ℝ) < 2)]
    norm_num
  · rw [witness_loss (by norm_num : (0 : ℝ) < 2)]
    exact Real.log_pos (by norm_num)


end KAM.AdditiveLogitInteraction
