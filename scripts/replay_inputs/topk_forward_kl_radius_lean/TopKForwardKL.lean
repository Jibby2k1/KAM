import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Option
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.TopKForwardKL

open scoped BigOperators

variable {ι : Type*} [Fintype ι]

noncomputable def divergence (p q : ι → ℝ) : ℝ :=
  ∑ i, p i * Real.log (p i / q i)

/-- The exact forward KL difference on a fixed positive support. -/
theorem divergence_difference (p r q : ι → ℝ) (hp : ∀ i, 0 < p i)
    (hr : ∀ i, 0 < r i) (hq : ∀ i, 0 < q i) :
    divergence p q - divergence p r = -(∑ i, p i * Real.log (q i / r i)) := by
  unfold divergence
  rw [← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [Real.log_div (ne_of_gt (hp i)) (ne_of_gt (hq i)),
    Real.log_div (ne_of_gt (hp i)) (ne_of_gt (hr i)),
    Real.log_div (ne_of_gt (hq i)) (ne_of_gt (hr i))]
  ring

/-- Forward KL has a supporting linear inequality in its probability argument. -/
theorem divergence_support (p r q : ι → ℝ) (hp : ∀ i, 0 < p i)
    (hr : ∀ i, 0 < r i) (hq : ∀ i, 0 < q i) :
    (∑ i, (p i / r i) * (r i - q i)) ≤ divergence p q - divergence p r := by
  rw [divergence_difference p r q hp hr hq, ← Finset.sum_neg_distrib]
  apply Finset.sum_le_sum
  intro i _
  have h := Real.log_le_sub_one_of_pos (div_pos (hq i) (hr i))
  have z := mul_le_mul_of_nonneg_left h (hp i).le
  have eq : (p i / r i) * (r i - q i) = -(p i * (q i / r i - 1)) := by
    field_simp [ne_of_gt (hr i)]
    ring
  linarith

theorem divergence_strict_support (p r q : ι → ℝ) (hp : ∀ i, 0 < p i)
    (hr : ∀ i, 0 < r i) (hq : ∀ i, 0 < q i) (changed : ∃ i, q i ≠ r i) :
    (∑ i, (p i / r i) * (r i - q i)) < divergence p q - divergence p r := by
  rw [divergence_difference p r q hp hr hq, ← Finset.sum_neg_distrib]
  have eq (i : ι) : (p i / r i) * (r i - q i) = -(p i * (q i / r i - 1)) := by
    field_simp [ne_of_gt (hr i)]
    ring
  apply Finset.sum_lt_sum
  · intro i _
    rw [eq i, neg_le_neg_iff]
    exact mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos (hq i) (hr i))) (hp i).le
  · obtain ⟨i, hi⟩ := changed
    refine ⟨i, Finset.mem_univ _, ?_⟩
    rw [eq i, neg_lt_neg_iff]
    exact mul_lt_mul_of_pos_left
      (Real.log_lt_sub_one_of_pos (div_pos (hq i) (hr i))
        (fun h => hi (by simpa using (div_eq_iff (ne_of_gt (hr i))).mp h))) (hp i)

variable [DecidableEq ι]

/-- One distinguished item has mass m. Each selected smaller opponent rises to m. -/
noncomputable def pooled (p : Option ι → ℝ) (S : Finset ι) (m : ℝ) : Option ι → ℝ
  | none => m
  | some i => if i ∈ S then max (p (some i)) m else p (some i)

noncomputable def deficit (p : Option ι → ℝ) (S : Finset ι) (m : ℝ) (i : ι) : ℝ :=
  if i ∈ S then max 0 (m - p (some i)) else 0

omit [Fintype ι] in
theorem pooled_as_increment (p : Option ι → ℝ) (S : Finset ι) (m : ℝ) (i : ι) :
    pooled p S m (some i) = p (some i) + deficit p S m i := by
  by_cases hs : i ∈ S
  · simp only [pooled, deficit, hs, if_true]
    by_cases h : m ≤ p (some i)
    · rw [max_eq_left h, max_eq_left (by linarith : m - p (some i) ≤ 0), add_zero]
    · have hm : p (some i) ≤ m := le_of_not_ge h
      rw [max_eq_right hm, max_eq_right (by linarith : 0 ≤ m - p (some i))]
      ring
  · simp [pooled, deficit, hs]

/-- The pooled star stays on the simplex exactly at the pooled balance. -/
theorem pooled_sum (p : Option ι → ℝ) (S : Finset ι) (m : ℝ)
    (balance : m + (∑ i, deficit p S m i) = p none) :
    (∑ i, pooled p S m i) = ∑ i, p i := by
  simp only [Fintype.sum_option, pooled_as_increment, Finset.sum_add_distrib]
  change m + _ = _
  linarith

omit [Fintype ι] in
theorem pooled_positive (p : Option ι → ℝ) (S : Finset ι) (m : ℝ)
    (hp : ∀ i, 0 < p i) (hm : 0 < m) : ∀ i, 0 < pooled p S m i := by
  intro i
  cases i with
  | none => exact hm
  | some i =>
      simp only [pooled]
      split
      · exact (hp (.some i)).trans_le (le_max_left _ _)
      · exact hp (.some i)

omit [Fintype ι] in
theorem pooled_feasible (p : Option ι → ℝ) (S : Finset ι) (m : ℝ)
    (i : ι) (hi : i ∈ S) : pooled p S m none ≤ pooled p S m (some i) := by
  simp only [pooled, hi, if_true]
  exact le_max_right _ _

omit [Fintype ι] in
theorem deficit_nonnegative (p : Option ι → ℝ) (S : Finset ι) (m : ℝ) (i : ι) :
    0 ≤ deficit p S m i := by
  by_cases hs : i ∈ S <;> simp [deficit, hs]

omit [Fintype ι] in
theorem deficit_active (p : Option ι → ℝ) (S : Finset ι) (m : ℝ) (i : ι)
    (h : deficit p S m i ≠ 0) :
    i ∈ S ∧ pooled p S m (some i) = m := by
  have hs : i ∈ S := by
    by_contra hn
    exact h (by simp [deficit, hn])
  refine ⟨hs, ?_⟩
  have hm : p (some i) ≤ m := by
    by_contra hn
    have hdiff : m - p (some i) ≤ 0 := by linarith [le_of_not_ge hn]
    exact h (by simp [deficit, hs, max_eq_left hdiff])
  simp [pooled, hs, max_eq_right hm]

omit [Fintype ι] in
/-- The multiplier is the normalized mass moved to the selected opponent. -/
theorem pooled_ratio (p : Option ι → ℝ) (S : Finset ι) (m : ℝ)
    (hp : ∀ i, 0 < p i) (hm : 0 < m) (i : ι) :
    p (some i) / pooled p S m (some i) = 1 - deficit p S m i / m := by
  by_cases h : deficit p S m i = 0
  · rw [h, zero_div, sub_zero, pooled_as_increment, h, add_zero, div_self (ne_of_gt (hp _))]
  · rw [(deficit_active p S m i h).2]
    have he := pooled_as_increment p S m i
    rw [(deficit_active p S m i h).2] at he
    -- Reconstruct p + deficit = m in the common denominator.
    field_simp [ne_of_gt hm]
    linarith

/-- Nonnegative prices at tied rows support the pooled vector on the whole star cone. -/
theorem pooled_support (p q : Option ι → ℝ) (S : Finset ι) (m : ℝ)
    (hp : ∀ i, 0 < p i) (hm : 0 < m) (mass : (∑ i, q i) = ∑ i, p i)
    (balance : m + (∑ i, deficit p S m i) = p none)
    (order : ∀ i ∈ S, q none ≤ q (some i)) :
    0 ≤ ∑ i, (p i / pooled p S m i) * (pooled p S m i - q i) := by
  let r : Option ι → ℝ := pooled p S m
  let w (i : ι) := deficit p S m i / m
  have own : p none / r none = 1 + ∑ i, w i := by
    change p none / m = _
    calc
      p none / m = (m + ∑ i, deficit p S m i) / m := by rw [balance]
      _ = 1 + ∑ i, w i := by
        rw [add_div, div_self (ne_of_gt hm)]
        simp only [w, div_eq_mul_inv, Finset.sum_mul]
  have next (i : ι) : p (some i) / r (some i) = 1 - w i := pooled_ratio p S m hp hm i
  have replacement (i : ι) :
      w i * ((r none - q none) - (r (some i) - q (some i))) ≥ 0 := by
    by_cases h : deficit p S m i = 0
    · simp [w, h]
    · obtain ⟨hs, hr⟩ := deficit_active p S m i h
      apply mul_nonneg (div_nonneg (deficit_nonnegative p S m i) hm.le)
      change (m - q none) - (pooled p S m (some i) - q (some i)) ≥ 0
      rw [hr]
      linarith [order i hs]
  have vanish : (∑ i, (r i - q i)) = 0 := by
    rw [Finset.sum_sub_distrib, pooled_sum p S m balance, mass, sub_self]
  change 0 ≤ ∑ i, (p i / r i) * (r i - q i)
  have expand : (∑ i, (p i / r i) * (r i - q i)) =
      (∑ i, (r i - q i)) + ∑ i, w i * ((r none - q none) - (r (some i) - q (some i))) := by
    simp only [Fintype.sum_option, own, next, sub_mul, mul_sub, one_mul,
      Finset.sum_sub_distrib, ← Finset.sum_mul]
    ring
  rw [expand, vanish, zero_add]
  exact Finset.sum_nonneg (fun i _ => replacement i)

/-- The pooled vector is the unique forward-KL minimizer for a fixed opponent set. -/
theorem pooled_optimal (p q : Option ι → ℝ) (S : Finset ι) (m : ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (hm : 0 < m) (mass : (∑ i, q i) = ∑ i, p i)
    (balance : m + (∑ i, deficit p S m i) = p none)
    (order : ∀ i ∈ S, q none ≤ q (some i)) :
    divergence p (pooled p S m) ≤ divergence p q ∧
      (divergence p (pooled p S m) = divergence p q → q = pooled p S m) := by
  have hr := pooled_positive p S m hp hm
  have support := pooled_support p q S m hp hm mass balance order
  refine ⟨sub_nonneg.mp (support.trans (divergence_support p _ q hp hr hq)), ?_⟩
  intro eq
  by_contra different
  have changed : ∃ i, q i ≠ pooled p S m i := by
    by_contra blocked
    push_neg at blocked
    exact different (funext blocked)
  have strict := divergence_strict_support p _ q hp hr hq changed
  linarith

omit [Fintype ι] in
theorem monotone_deficit (p : Option ι → ℝ) (S : Finset ι) (i : ι) :
    Monotone (fun m => deficit p S m i) := by
  intro a b h
  by_cases hs : i ∈ S
  · simpa only [deficit, hs, if_true] using max_le_max (le_refl (0:ℝ)) (sub_le_sub_right h _)
  · simp [deficit, hs]

omit [Fintype ι] in
theorem continuous_deficit (p : Option ι → ℝ) (S : Finset ι) (i : ι) :
    Continuous (fun m => deficit p S m i) := by
  by_cases hs : i ∈ S
  · simpa only [deficit, hs, if_true] using continuous_const.max (continuous_id.sub
      (continuous_const : Continuous (fun _ : ℝ => p (some i))))
  · simp only [deficit, hs, if_false]
    exact continuous_const

/-- A positive star has a unique pooling threshold, also when no move is needed. -/
theorem unique_positive_balance (p : Option ι → ℝ) (S : Finset ι) (hp : ∀ i, 0 < p i) :
    ∃! m, 0 < m ∧ m + (∑ i, deficit p S m i) = p none := by
  let f (m : ℝ) := m + ∑ i, deficit p S m i
  have mono : StrictMono f := by
    intro a b h
    have s : (∑ i, deficit p S a i) ≤ ∑ i, deficit p S b i :=
      Finset.sum_le_sum (fun i _ => monotone_deficit p S i h.le)
    exact add_lt_add_of_lt_of_le h s
  have c : Continuous f := continuous_id.add <| continuous_finset_sum _ (fun i _ =>
    continuous_deficit p S i)
  have atZero : f 0 = 0 := by
    have h (i : ι) : deficit p S 0 i = 0 := by
      by_cases hs : i ∈ S
      · simpa [deficit, hs] using (hp (some i)).le
      · simp [deficit, hs]
    simp [f, h]
  have atHigh : p none ≤ f (p none) := by
    have h : 0 ≤ ∑ i, deficit p S (p none) i := Finset.sum_nonneg
      (fun i _ => deficit_nonnegative p S _ i)
    dsimp [f]
    linarith
  have target : p none ∈ Set.Icc (f 0) (f (p none)) := ⟨by simpa [atZero] using (hp none).le, atHigh⟩
  obtain ⟨x, hx, reached⟩ := intermediate_value_Icc (hp none).le c.continuousOn target
  have xpos : 0 < x := by
    have nonzero : x ≠ 0 := by
      intro hz
      rw [hz, atZero] at reached
      exact (ne_of_gt (hp none)) reached.symm
    exact lt_of_le_of_ne hx.1 (Ne.symm nonzero)
  exact ⟨x, ⟨xpos, reached⟩, fun y hy => mono.injective (hy.2.trans reached.symm)⟩

section Exchange

variable {α : Type*} [Fintype α] [DecidableEq α]

/-- Swapping a higher score to a higher reference probability cannot increase KL. -/
theorem divergence_swap (p q : α → ℝ) (a b : α) (ab : a ≠ b)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (pa : p b ≤ p a) (qb : q a ≤ q b) :
    divergence p (q ∘ Equiv.swap a b) ≤ divergence p q := by
  let Δ (i : α) := p i * Real.log (q (Equiv.swap a b i) / q i)
  have N : (∑ i, Δ i) = Δ a + Δ b := by
    calc
      (∑ i, Δ i) = ∑ i ∈ ({a,b} : Finset α), Δ i := by
        symm
        apply Finset.sum_subset (Finset.subset_univ _)
        intro x _ outside
        have h1 : x ≠ a := by
          intro h
          exact outside (by simp [h])
        have h2 : x ≠ b := by
          intro h
          exact outside (by simp [h])
        simp [Δ, Equiv.swap_apply_of_ne_of_ne h1 h2, div_self (ne_of_gt (hq x))]
      _ = Δ a + Δ b := by simp [Finset.sum_insert, ab]
  have D : Δ a + Δ b = (p a - p b) * (Real.log (q b) - Real.log (q a)) := by
    simp only [Δ, Equiv.swap_apply_left, Equiv.swap_apply_right]
    rw [Real.log_div (ne_of_gt (hq b)) (ne_of_gt (hq a)),
      Real.log_div (ne_of_gt (hq a)) (ne_of_gt (hq b))]
    ring
  have h := divergence_difference p q (q ∘ Equiv.swap a b) hp hq
    (fun i => hq (Equiv.swap a b i))
  change divergence p (q ∘ Equiv.swap a b) - divergence p q = -(∑ i, Δ i) at h
  rw [N,D] at h
  have sign := mul_nonneg (sub_nonneg.mpr pa)
    (sub_nonneg.mpr ((Real.log_le_log_iff (hq a) (hq b)).2 qb))
  linarith

theorem sum_swap (q : α → ℝ) (a b : α) :
    (∑ i, q (Equiv.swap a b i)) = ∑ i, q i :=
  Fintype.sum_equiv (Equiv.swap a b) _ _ (fun _ => rfl)

end Exchange

/-- When a stronger opponent replaces a weaker one, there is a feasible move of no greater KL. -/
theorem replace_weaker (p q : Option ι → ℝ) (S : Finset ι) (a b : ι)
    (ha : a ∉ S) (hb : b ∈ S) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (stronger : p (some b) ≤ p (some a)) (ord : ∀ i ∈ S, q none ≤ q (some i)) :
    ∃ r : Option ι → ℝ, (∀ i, 0 < r i) ∧ (∑ i, r i) = (∑ i, q i) ∧
      (∀ i ∈ insert a (S.erase b), r none ≤ r (some i)) ∧ divergence p r ≤ divergence p q := by
  by_cases valid : q none ≤ q (some a)
  · refine ⟨q,hq,rfl,?_,le_rfl⟩
    intro i hi
    rcases Finset.mem_insert.mp hi with eq | other
    · rwa [eq]
    · exact ord i (Finset.mem_erase.mp other).2
  · have ab : a ≠ b := fun eq => ha (eq ▸ hb)
    have ab' : (some a : Option ι) ≠ some b := fun h => ab (Option.some.inj h)
    let e := Equiv.swap (some a : Option ι) (some b)
    let r := q ∘ e
    have opp : q (some a) ≤ q (some b) := (lt_of_not_ge valid).le.trans (ord b hb)
    have noneFix : e none = none := by
      apply Equiv.swap_apply_of_ne_of_ne <;> simp
    refine ⟨r,fun i => hq (e i),sum_swap q _ _,?_,divergence_swap p q _ _ ab' hp hq stronger opp⟩
    intro i hi
    change q (e none) ≤ q (e (some i))
    rw [noneFix]
    rcases Finset.mem_insert.mp hi with eq | other
    · subst i
      simpa [e] using ord b hb
    · obtain ⟨ne, member⟩ := Finset.mem_erase.mp other
      have neA : i ≠ a := by
        intro eq
        exact ha (eq ▸ member)
      have fix : e (some i) = some i := Equiv.swap_apply_of_ne_of_ne
        (fun h => neA (Option.some.inj h)) (fun h => ne (Option.some.inj h))
      rw [fix]
      exact ord i member

/-- The strongest legal roster has an admissible probability field no farther than any equal-size roster. -/
theorem strongest_dominates (p : Option ι → ℝ) (T : Finset ι) (hp : ∀ i, 0 < p i)
    (strongest : ∀ a ∈ T, ∀ b ∉ T, p (some b) ≤ p (some a))
    (S : Finset ι) (q : Option ι → ℝ) (hq : ∀ i, 0 < q i)
    (card : S.card = T.card) (ord : ∀ i ∈ S, q none ≤ q (some i)) :
    ∃ r : Option ι → ℝ, (∀ i, 0 < r i) ∧ (∑ i, r i) = (∑ i, q i) ∧
      (∀ i ∈ T, r none ≤ r (some i)) ∧ divergence p r ≤ divergence p q := by
  generalize measure : (T \ S).card = d
  induction d using Nat.strong_induction_on generalizing S q with
  | h d ih =>
    by_cases eq : S = T
    · exact ⟨q,hq,rfl,eq ▸ ord,le_rfl⟩
    · have TnS : ¬ T ⊆ S := fun subset => eq (Finset.eq_of_subset_of_card_le subset card.le).symm
      have SnT : ¬ S ⊆ T := fun subset => eq (Finset.eq_of_subset_of_card_le subset card.ge)
      obtain ⟨a, amem⟩ := Finset.sdiff_nonempty.mpr TnS
      obtain ⟨b, bmem⟩ := Finset.sdiff_nonempty.mpr SnT
      obtain ⟨atT,anS⟩ := Finset.mem_sdiff.mp amem
      obtain ⟨btS,bnT⟩ := Finset.mem_sdiff.mp bmem
      obtain ⟨shift,shift_pos,shift_mass,shift_ord,shift_kl⟩ :=
        replace_weaker p q S a b anS btS hp hq (strongest a atT b bnT) ord
      let S' := insert a (S.erase b)
      have diff : T \ S' = (T \ S).erase a := by
        ext i
        simp only [S', Finset.mem_sdiff, Finset.mem_insert, Finset.mem_erase]
        by_cases iT : i ∈ T
        · have neB : i ≠ b := by
            intro h
            exact bnT (h ▸ iT)
          simp only [iT, true_and, not_or]
          tauto
        · simp [iT]
      have reduces : (T \ S').card < d := by
        rw [diff, ← measure]
        exact Finset.card_erase_lt_of_mem amem
      have card' : S'.card = T.card := by
        change (insert a (S.erase b)).card = _
        rw [Finset.card_insert_of_notMem (fun r => anS (Finset.mem_erase.mp r).2),
          Finset.card_erase_add_one btS, card]
      obtain ⟨r,rpos,rmass,rt,rk⟩ := ih (T \ S').card reduces S' shift shift_pos card' shift_ord rfl
      exact ⟨r,rpos,rmass.trans shift_mass,rt,rk.trans shift_kl⟩

theorem strongest_pool_optimal (p q : Option ι → ℝ) (T S : Finset ι) (m : ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (hm : 0 < m) (mass : (∑ i, q i) = ∑ i, p i)
    (balance : m + (∑ i, deficit p T m i) = p none)
    (strongest : ∀ a ∈ T, ∀ b ∉ T, p (some b) ≤ p (some a))
    (card : S.card = T.card) (order : ∀ i ∈ S, q none ≤ q (some i)) :
    divergence p (pooled p T m) ≤ divergence p q := by
  obtain ⟨r,hr,hrmass,hro,rkl⟩ := strongest_dominates p T hp strongest S q hq card order
  exact (pooled_optimal p r T m hp hr hm (hrmass.trans mass) balance hro).1.trans rkl


noncomputable def mix {α : Type*} (r u : α → ℝ) (t : ℝ) (i : α) : ℝ :=
  (1 - t)*r i + t*u i

theorem divergence_mix_continuous_at_zero {α : Type*} [Fintype α] (p r u : α → ℝ)
    (hr : ∀ i, 0 < r i) : ContinuousAt (fun t => divergence p (mix r u t)) 0 := by
  have terms (i : α) : ContinuousAt (fun t => p i * Real.log (p i / mix r u t i)) 0 := by
    have linear : Continuous (fun t => mix r u t i) := by
      unfold mix
      exact ((continuous_const.sub continuous_id).mul continuous_const).add
        (continuous_id.mul continuous_const)
    have atZero : mix r u 0 i = r i := by simp [mix]
    have ratio : ContinuousAt (fun t => p i / mix r u t i) 0 :=
      continuousAt_const.div linear.continuousAt (by rw [atZero]; exact ne_of_gt (hr i))
    by_cases hz : p i = 0
    · simp only [hz, zero_mul]
      exact continuousAt_const
    · exact continuousAt_const.mul (ratio.log (div_ne_zero hz (by rw [atZero]; exact ne_of_gt (hr i))))
  classical
  have sums (s : Finset α) : ContinuousAt (fun t =>
      ∑ i ∈ s, p i * Real.log (p i / mix r u t i)) 0 := by
    induction s using Finset.induction_on with
    | empty => simpa using (continuousAt_const : ContinuousAt (fun _ : ℝ => (0:ℝ)) 0)
    | insert x s hx ih =>
      simp only [Finset.sum_insert hx]
      exact (terms x).add ih
  exact sums Finset.univ

omit [DecidableEq ι] in
/-- A weak boundary point can be approached by strict winners over the target. -/
theorem strict_approaches_boundary (p r u : Option ι → ℝ) (S : Finset ι) (ε : ℝ)
    (hp : ∀ i, 0 < r i) (hu : ∀ i, 0 < u i) (mass : (∑ i, u i) = ∑ i, r i)
    (weak : ∀ i ∈ S, r none ≤ r (some i)) (strong : ∀ i ∈ S, u none < u (some i))
    (pos : 0 < ε) :
    ∃ q : Option ι → ℝ, (∀ i, 0 < q i) ∧ (∑ i, q i) = (∑ i, r i) ∧
      (∀ i ∈ S, q none < q (some i)) ∧ divergence p q < divergence p r + ε := by
  have c := divergence_mix_continuous_at_zero p r u hp
  obtain ⟨δ, hδ, near⟩ := Metric.continuousAt_iff.mp c ε pos
  let t : ℝ := min (δ/2) (1/2)
  have ht : 0 < t := lt_min (by linarith) (by norm_num)
  have small : t < δ := (min_le_left _ _).trans_lt (by linarith)
  have one : t ≤ 1 := (min_le_right _ _).trans (by norm_num)
  have distance : dist t 0 < δ := by simpa [Real.dist_eq, abs_of_pos ht] using small
  have close := near distance
  have r0 : mix r u 0 = r := by funext i; simp [mix]
  rw [r0, Real.dist_eq] at close
  refine ⟨mix r u t, ?_, ?_, ?_, ?_⟩
  · intro i
    apply add_pos_of_nonneg_of_pos
    · exact mul_nonneg (sub_nonneg.mpr one) (hp i).le
    · exact mul_pos ht (hu i)
  · unfold mix
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum, mass]
    ring
  · intro i hi
    unfold mix
    apply add_lt_add_of_le_of_lt
    · exact mul_le_mul_of_nonneg_left (weak i hi) (sub_nonneg.mpr one)
    · exact mul_lt_mul_of_pos_left (strong i hi) ht
  · linarith [(abs_lt.mp close).2]

omit [DecidableEq ι] in
theorem positive_strict_reference (p : Option ι → ℝ) (hp : ∀ i, 0 < p i) :
    ∃ u : Option ι → ℝ, (∀ i, 0 < u i) ∧ (∑ i, u i) = (∑ i, p i) ∧
      (∀ i : ι, u none < u (some i)) := by
  let c := (∑ i, p i) / (1 + 2*(Fintype.card ι : ℝ))
  have total : 0 < ∑ i, p i := by
    rw [Fintype.sum_option]
    exact add_pos_of_pos_of_nonneg (hp none) (Finset.sum_nonneg (fun i _ => (hp (some i)).le))
  have dc : (0:ℝ) < 1+2*(Fintype.card ι : ℝ) := by positivity
  have hc : 0 < c := div_pos total dc
  let u : Option ι → ℝ := fun i => i.elim c (fun _ => 2*c)
  refine ⟨u, ?_, ?_, ?_⟩
  · intro i
    cases i with
    | none => exact hc
    | some i => simpa [u] using mul_pos (by norm_num : (0:ℝ) < 2) hc
  · rw [Fintype.sum_option]
    change c + (∑ _ : ι, 2*c) = _
    simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    have eq : c * (1 + 2*(Fintype.card ι : ℝ)) = ∑ i, p i :=
      (div_mul_cancel₀ _ (ne_of_gt dc))
    linarith
  · intro i
    change c < 2*c
    linarith

/-- Strict loss of a top-k target has the same infimum as the weak star boundary. -/
theorem strongest_pool_strict_infimum (p : Option ι → ℝ) (T : Finset ι) (m ε : ℝ)
    (hp : ∀ i, 0 < p i) (hm : 0 < m) (pos : 0 < ε)
    (balance : m + (∑ i, deficit p T m i) = p none) :
    ∃ q : Option ι → ℝ, (∀ i, 0 < q i) ∧ (∑ i, q i) = (∑ i, p i) ∧
      (∀ i ∈ T, q none < q (some i)) ∧ divergence p q < divergence p (pooled p T m) + ε := by
  obtain ⟨u,hu,sum,order⟩ := positive_strict_reference p hp
  have rsum := pooled_sum p T m balance
  obtain ⟨q,hq,qs,strict,close⟩ := strict_approaches_boundary p (pooled p T m) u T ε
    (pooled_positive p T m hp hm) hu (sum.trans rsum.symm)
    (pooled_feasible p T m) (fun i _ => order i) pos
  exact ⟨q,hq,qs.trans rsum,strict,close⟩

noncomputable def dilute {α : Type*} (mass : ℝ) (p : α → ℝ) : Option α → ℝ
  | none => 1-mass
  | some i => mass*p i

/-- Common untouched mass preserves every within-group ratio. -/
theorem dilute_ratio {α : Type*} (p : α → ℝ) (mass : ℝ) (hm : 0 < mass) (i j : α) :
    dilute mass p (some i) / dilute mass p (some j) = p i / p j := by
  change (mass*p i) / (mass*p j) = _
  exact mul_div_mul_left _ _ (ne_of_gt hm)

/-- Identical log odds can have arbitrarily small absolute forward-KL cost. -/
theorem dilute_divergence {α : Type*} [Fintype α] (p q : α → ℝ) (mass : ℝ) (hm : 0 < mass)
    (hsmall : mass < 1) :
    divergence (dilute mass p) (dilute mass q) = mass * divergence p q := by
  unfold divergence
  rw [Fintype.sum_option, Finset.mul_sum]
  have cancel (i : α) :
      (mass*p i) / (mass*q i) = p i / q i := by
    exact mul_div_mul_left _ _ (ne_of_gt hm)
  simp only [dilute, cancel, div_self (ne_of_gt (sub_pos.mpr hsmall)), Real.log_one, mul_zero, zero_add,
    mul_assoc]

end KAM.TopKForwardKL
