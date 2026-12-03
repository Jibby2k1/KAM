import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Finset.Union
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.GroupedMarginFailures

open scoped BigOperators InnerProductSpace

variable {G : Type*} [DecidableEq G]
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def mismatch (w : E) (d : G → ℝ) (a : G → E) (g : G) : ℝ :=
  d g - ⟪w, a g⟫_ℝ

noncomputable def upper (B : ℝ) (d : G → ℝ) (a : G → E) (g : G) : ℝ :=
  d g + B * ‖a g‖

noncomputable def lower (B : ℝ) (d : G → ℝ) (a : G → E) (g : G) : ℝ :=
  d g - B * ‖a g‖

omit [DecidableEq G] in
/-- Each group mismatch lies inside the certificate's signed interval. -/
theorem mismatch_enclosed (w : E) (d : G → ℝ) (a : G → E) (B : ℝ) (cap : ‖w‖ ≤ B) (g : G) :
    lower B d a g ≤ mismatch w d a g ∧ mismatch w d a g ≤ upper B d a g := by
  have both := abs_real_inner_le_norm w (a g)
  have wide := both.trans (mul_le_mul_of_nonneg_right cap (norm_nonneg _))
  obtain ⟨neg, pos⟩ := abs_le.mp wide
  unfold lower mismatch upper
  exact ⟨by linarith, by linarith⟩

omit [DecidableEq G] in
/-- Summing first preserves cancellation before applying the global norm bound. -/
theorem total_lower (T : Finset G) (w : E) (d : G → ℝ) (a : G → E) (B : ℝ) (cap : ‖w‖ ≤ B) :
    (∑ g ∈ T, d g) - B * ‖∑ g ∈ T, a g‖ ≤ ∑ g ∈ T, mismatch w d a g := by
  simp only [mismatch, Finset.sum_sub_distrib, ← inner_sum]
  have h := (real_inner_le_norm w (∑ g ∈ T, a g)).trans
    (mul_le_mul_of_nonneg_right cap (norm_nonneg _))
  linarith

omit [DecidableEq G] in
/-- A nonnegative threshold encloses every budgeted subset sum. -/
theorem selected_sum_le_threshold (T F : Finset G) (c : G → ℝ) (r : ℕ) (τ : ℝ)
    (sub : F ⊆ T) (many : F.card ≤ r) (nonnegative : 0 ≤ τ) :
    (∑ g ∈ F, c g) ≤ (r:ℝ)*τ + ∑ g ∈ T, max 0 (c g - τ) := by
  have term (g : G) : c g ≤ τ + max 0 (c g - τ) := by
    linarith [le_max_right (0:ℝ) (c g - τ)]
  calc
    (∑ g ∈ F, c g) ≤ ∑ g ∈ F, (τ + max 0 (c g - τ)) :=
      Finset.sum_le_sum (fun g _ => term g)
    _ = (F.card:ℝ)*τ + ∑ g ∈ F, max 0 (c g - τ) := by
      rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
    _ ≤ (r:ℝ)*τ + ∑ g ∈ T, max 0 (c g - τ) := by
      apply add_le_add (mul_le_mul_of_nonneg_right (by exact_mod_cast many) nonnegative)
      exact Finset.sum_le_sum_of_subset_of_nonneg sub (fun i _ _ => le_max_left _ _)

omit [DecidableEq G] in
/-- A valid cutoff on the selected and omitted caps gives the exact top-r sum. -/
theorem threshold_envelope_attains (T R : Finset G) (c : G → ℝ) (τ : ℝ)
    (sub : R ⊆ T) (high : ∀ g ∈ R, τ ≤ c g)
    (low : ∀ g ∈ T, g ∉ R → c g ≤ τ) :
    (R.card:ℝ)*τ + (∑ g ∈ T, max 0 (c g - τ)) = ∑ g ∈ R, c g := by
  have rest : (∑ g ∈ R, max 0 (c g - τ)) = ∑ g ∈ T, max 0 (c g - τ) :=
    Finset.sum_subset sub (fun i it ir => max_eq_left (sub_nonpos.mpr (low i it ir)))
  rw [← rest]
  have exact_tail : (∑ g ∈ R, max 0 (c g - τ)) = ∑ g ∈ R, (c g - τ) := by
    apply Finset.sum_congr rfl
    intro g hg
    exact max_eq_right (sub_nonneg.mpr (high g hg))
  rw [exact_tail, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  ring

/-- If a whole group succeeds then every nonnegative weighted deficit is nonpositive. -/
theorem feasible_weighted_group {J : Type*} (rows : Finset J) (multiplier margin γ : J → ℝ)
    (positive : ∀ j ∈ rows, 0 ≤ multiplier j) (success : ∀ j ∈ rows, γ j ≤ margin j) :
    (∑ j ∈ rows, multiplier j * (γ j - margin j)) ≤ 0 :=
  Finset.sum_nonpos (fun j hj => mul_nonpos_of_nonneg_of_nonpos (positive j hj)
    (sub_nonpos.mpr (success j hj)))

/-- One certified positive group lower bound forces failure of that whole group. -/
theorem positive_group_forces_failure (T F : Finset G) (w : E) (d : G → ℝ) (a : G → E)
    (B : ℝ) (g : G) (gt : g ∈ T) (norm : ‖w‖ ≤ B)
    (good : ∀ i ∈ T, i ∉ F → mismatch w d a i ≤ 0)
    (strict : 0 < lower B d a g) :
    g ∈ F := by
  by_contra h
  have h1 := (mismatch_enclosed w d a B norm g).1
  have h2 := good g gt h
  linarith

/-- The remaining failure budget only has to account for space outside a proven forced set. -/
theorem forced_set_capacity (T F forced : Finset G) (w : E) (d : G → ℝ) (a : G → E)
    (B τ : ℝ) (r : ℕ) (norm : ‖w‖ ≤ B) (failed : F ⊆ T) (known : forced ⊆ F)
    (remaining : (F \ forced).card ≤ r) (cutoff_nonnegative : 0 ≤ τ)
    (good : ∀ i ∈ T, i ∉ F → mismatch w d a i ≤ 0) :
    (∑ g ∈ T, d g) - B * ‖∑ g ∈ T, a g‖ ≤
      (∑ g ∈ forced, upper B d a g) + (r:ℝ)*τ +
        ∑ g ∈ T \ forced, max 0 (upper B d a g - τ) := by
  have collapse : (∑ g ∈ T, mismatch w d a g) ≤ ∑ g ∈ F, mismatch w d a g := by
    have decompose := Finset.sum_sdiff failed (f := mismatch w d a)
    have other : (∑ g ∈ T \ F, mismatch w d a g) ≤ 0 :=
      Finset.sum_nonpos fun i hi => good i (Finset.mem_sdiff.mp hi).1 (Finset.mem_sdiff.mp hi).2
    rw [← decompose]
    linarith
  have cap : (∑ g ∈ F, mismatch w d a g) ≤ ∑ g ∈ F, upper B d a g :=
    Finset.sum_le_sum (fun g _ => (mismatch_enclosed w d a B norm g).2)
  have split := Finset.sum_sdiff known (f := upper B d a)
  have outside : F \ forced ⊆ T \ forced := by
    intro x hx
    exact Finset.mem_sdiff.mpr ⟨failed (Finset.mem_sdiff.mp hx).1, (Finset.mem_sdiff.mp hx).2⟩
  have tail := selected_sum_le_threshold (T \ forced) (F \ forced) (upper B d a)
    r τ outside remaining cutoff_nonnegative
  have all := (total_lower T w d a B norm).trans (collapse.trans cap)
  linarith

/-- If forced groups plus the largest allowed caps fail to cover the deficit, more groups fail. -/
theorem strictly_more_failures (T F forced : Finset G) (w : E) (d : G → ℝ) (a : G → E)
    (B τ : ℝ) (r : ℕ) (norm : ‖w‖ ≤ B) (failed : F ⊆ T) (known : forced ⊆ F)
    (cutoff_nonnegative : 0 ≤ τ) (good : ∀ i ∈ T, i ∉ F → mismatch w d a i ≤ 0)
    (separated : (∑ g ∈ forced, upper B d a g) + (r:ℝ)*τ +
      (∑ g ∈ T \ forced, max 0 (upper B d a g - τ)) <
        (∑ g ∈ T, d g) - B * ‖∑ g ∈ T, a g‖) :
    forced.card + r < F.card := by
  have split := Finset.card_sdiff_add_card_eq_card known
  by_contra h
  have remaining : (F \ forced).card ≤ r := by omega
  have cover := forced_set_capacity T F forced w d a B τ r norm failed known
    remaining cutoff_nonnegative good
  exact (not_lt_of_ge cover) separated


/-- Independent certificates can force different groups without counting any group twice. -/
theorem multiple_trials_force {J : Type*} (T F : Finset G) (trials : Finset J)
    (w : E) (deficits : J → G → ℝ) (features : J → G → E) (B : ℝ) (norm : ‖w‖ ≤ B)
    (good : ∀ j ∈ trials, ∀ g ∈ T, g ∉ F → mismatch w (deficits j) (features j) g ≤ 0) :
    T.filter (fun g => ∃ j ∈ trials, 0 < lower B (deficits j) (features j) g) ⊆ F := by
  intro g hg
  obtain ⟨mem, j, jt, separated⟩ := Finset.mem_filter.mp hg
  exact positive_group_forces_failure T F w (deficits j) (features j) B g mem norm (good j jt) separated

/-- Disjoint local witnesses allow their integer obstruction counts to be added. -/
theorem add_disjoint_obstructions {J : Type*} (blocks : Finset J) (F : Finset G)
    (parts : J → Finset G) (counts : J → ℕ)
    (pairwise : (blocks : Set J).PairwiseDisjoint parts)
    (certified : ∀ j ∈ blocks, counts j ≤ (F ∩ parts j).card) :
    (∑ j ∈ blocks, counts j) ≤ F.card := by
  let observed (j : J) := F ∩ parts j
  have noOverlap : (blocks : Set J).PairwiseDisjoint observed := by
    intro i hi j hj ne
    exact Finset.disjoint_left.mpr fun _ u v => Finset.disjoint_left.mp (pairwise hi hj ne)
      (Finset.mem_inter.mp u).2 (Finset.mem_inter.mp v).2
  have countUnion : (blocks.biUnion observed).card = ∑ j ∈ blocks, (observed j).card :=
    Finset.card_biUnion noOverlap
  have covered : blocks.biUnion observed ⊆ F := by
    intro x mx
    obtain ⟨j, _, h⟩ := Finset.mem_biUnion.mp mx
    exact (Finset.mem_inter.mp h).1
  calc
    (∑ j ∈ blocks, counts j) ≤ ∑ j ∈ blocks, (observed j).card := Finset.sum_le_sum certified
    _ = (blocks.biUnion observed).card := countUnion.symm
    _ ≤ F.card := Finset.card_le_card covered

/-- A two-endpoint group contraction needs only exact vector energies and their paired inner products. -/
theorem two_dyad_energy {I J : Type*} [Fintype I] [Fintype J] (x y : I → ℝ) (u v : J → ℝ) :
    (∑ i, ∑ j, (x i*u j + y i*v j)^2) =
      (∑ i, x i^2)*(∑ j, u j^2) + (∑ i, y i^2)*(∑ j, v j^2) +
      2*(∑ i, x i*y i)*(∑ j, u j*v j) := by
  have row (i : I) : (∑ j, (x i*u j + y i*v j)^2) =
      x i^2*(∑ j, u j^2) + y i^2*(∑ j, v j^2) + (2*(x i*y i))*(∑ j, u j*v j) := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp_rw [row, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum]

end KAM.GroupedMarginFailures
