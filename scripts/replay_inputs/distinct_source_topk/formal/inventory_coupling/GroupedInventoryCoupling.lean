import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.GroupedInventoryCoupling

open scoped BigOperators

variable {I J : Type*} [Fintype I] [Fintype J]

/-- A finite nonnegative coupling is admitted separately from these two exact marginal identities. -/
def Marginals (c : I → J → ℝ) (left : I → ℝ) (right : J → ℝ) : Prop :=
  (∀ i, ∑ j, c i j = left i) ∧ (∀ j, ∑ i, c i j = right j)

noncomputable def liftSum (c : I → J → ℝ) (f : I → J → ℝ) : ℝ :=
  ∑ i, ∑ j, c i j * f i j

noncomputable def expMass (weight score : I → ℝ) : ℝ :=
  ∑ i, weight i * Real.exp (score i)

/-- Integrate an arbitrary left-slot test on the lift using the stated left marginal. -/
theorem liftSum_left (c : I → J → ℝ) (left : I → ℝ) (right : J → ℝ)
    (marginals : Marginals c left right) (f : I → ℝ) :
    liftSum c (fun i _ => f i) = ∑ i, left i * f i := by
  unfold liftSum
  apply Finset.sum_congr rfl
  intro i _
  rw [← Finset.sum_mul, marginals.1 i]

/-- Integrate an arbitrary right-slot test on the same lift using the right marginal. -/
theorem liftSum_right (c : I → J → ℝ) (left : I → ℝ) (right : J → ℝ)
    (marginals : Marginals c left right) (f : J → ℝ) :
    liftSum c (fun _ j => f j) = ∑ j, right j * f j := by
  unfold liftSum
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  rw [← Finset.sum_mul, marginals.2 j]

/-- All slots have equal mass within each physical source. -/
noncomputable def uniform (X : Type*) [Fintype X] (_ : X) : ℝ :=
  (Fintype.card X : ℝ)⁻¹

theorem sum_uniform (X : Type*) [Fintype X] [Nonempty X] :
    (∑ x : X, uniform X x) = 1 := by
  have cardinality : (Fintype.card X : ℝ) ≠ 0 := by
    exact_mod_cast (Fintype.card_pos (α := X)).ne'
  simp only [uniform, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  exact mul_inv_cancel₀ cardinality

theorem uniform_expMass_positive [Nonempty I] (score : I → ℝ) :
    0 < expMass (uniform I) score := by
  have cardinality : 0 < (Fintype.card I : ℝ) := by
    exact_mod_cast Fintype.card_pos (α := I)
  unfold expMass uniform
  exact Finset.sum_pos (fun i _ => mul_pos (inv_pos.mpr cardinality) (Real.exp_pos (score i)))
    Finset.univ_nonempty

/-- A valid lift exists for any two nonempty finite inventories, including unequal sizes. -/
theorem product_uniform_marginals [Nonempty I] [Nonempty J] :
    Marginals (fun (i : I) (j : J) => uniform I i * uniform J j) (uniform I) (uniform J) := by
  constructor
  · intro i
    rw [← Finset.mul_sum, sum_uniform J, mul_one]
  · intro j
    rw [← Finset.sum_mul, sum_uniform I, one_mul]

/-- A pointwise edit envelope applies only on positive-mass matches in the coupling. -/
theorem expMass_sandwich (c : I → J → ℝ) (left s : I → ℝ) (right t : J → ℝ)
    (marginals : Marginals c left right) (nonneg : ∀ i j, 0 ≤ c i j)
    (a b : ℝ) (bounds : ∀ i j, 0 < c i j → a ≤ t j - s i ∧ t j - s i ≤ b) :
    Real.exp a * expMass left s ≤ expMass right t ∧
      expMass right t ≤ Real.exp b * expMass left s := by
  have oldMass : liftSum c (fun i _ => Real.exp (s i)) = expMass left s :=
    liftSum_left c left right marginals (fun i => Real.exp (s i))
  have newMass : liftSum c (fun _ j => Real.exp (t j)) = expMass right t :=
    liftSum_right c left right marginals (fun j => Real.exp (t j))
  rw [← oldMass, ← newMass]
  unfold liftSum
  constructor
  · simp only [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro i _
    apply Finset.sum_le_sum
    intro j _
    by_cases zero : c i j = 0
    · simp [zero]
    have positive : 0 < c i j := lt_of_le_of_ne (nonneg i j) (Ne.symm zero)
    have leScore : a + s i ≤ t j := by linarith [(bounds i j positive).1]
    calc
      Real.exp a * (c i j * Real.exp (s i)) =
          c i j * Real.exp (a + s i) := by rw [Real.exp_add]; ring
      _ ≤ c i j * Real.exp (t j) :=
          mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr leScore) (nonneg i j)
  · simp only [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro i _
    apply Finset.sum_le_sum
    intro j _
    by_cases zero : c i j = 0
    · simp [zero]
    have positive : 0 < c i j := lt_of_le_of_ne (nonneg i j) (Ne.symm zero)
    have leScore : t j ≤ b + s i := by linarith [(bounds i j positive).2]
    calc
      c i j * Real.exp (t j) ≤ c i j * Real.exp (b + s i) :=
          mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr leScore) (nonneg i j)
      _ = Real.exp b * (c i j * Real.exp (s i)) := by rw [Real.exp_add]; ring

/-- For uniform marginals this is exactly the log-mean-exp source score envelope. -/
theorem logMass_bounds (c : I → J → ℝ) (left s : I → ℝ) (right t : J → ℝ)
    (marginals : Marginals c left right) (nonneg : ∀ i j, 0 ≤ c i j)
    (a b : ℝ) (bounds : ∀ i j, 0 < c i j → a ≤ t j - s i ∧ t j - s i ≤ b)
    (positive : 0 < expMass left s) :
    a ≤ Real.log (expMass right t) - Real.log (expMass left s) ∧
      Real.log (expMass right t) - Real.log (expMass left s) ≤ b := by
  obtain ⟨lower, upper⟩ := expMass_sandwich c left s right t marginals nonneg a b bounds
  have lowPositive : 0 < Real.exp a * expMass left s := mul_pos (Real.exp_pos a) positive
  have newPositive : 0 < expMass right t := lt_of_lt_of_le lowPositive lower
  have logLower := Real.log_le_log lowPositive lower
  have logUpper := Real.log_le_log newPositive upper
  rw [Real.log_mul (Real.exp_pos a).ne' positive.ne', Real.log_exp] at logLower
  rw [Real.log_mul (Real.exp_pos b).ne' positive.ne', Real.log_exp] at logUpper
  constructor <;> linarith

/-- The same group set remains a strict top-k support when each cross-boundary pair clears
    the relevant worst-case group-specific score shifts. Ties need a separate policy. -/
theorem strict_cutoff {G : Type*} (support : Finset G) (old new lower upper : G → ℝ)
    (interval : ∀ g, lower g ≤ new g - old g ∧ new g - old g ≤ upper g)
    (gap : ∀ g ∈ support, ∀ h ∉ support, upper h - lower g < old g - old h) :
    ∀ g ∈ support, ∀ h ∉ support, new h < new g := by
  intro g hg h hh
  linarith [(interval g).1, (interval h).2, gap g hg h hh]

/-- The sourcewise inventories may have different types and multiplicities for every source.
    A positive envelope margin directly certifies the same group support. -/
theorem cutoff_from_uniform_couplings {G : Type*} (oldSlots newSlots : G → Type*)
    [∀ g, Fintype (oldSlots g)] [∀ g, Fintype (newSlots g)] [∀ g, Nonempty (oldSlots g)]
    (support : Finset G)
    (c : (g : G) → oldSlots g → newSlots g → ℝ)
    (s : (g : G) → oldSlots g → ℝ) (t : (g : G) → newSlots g → ℝ) (a b : G → ℝ)
    (marginals : ∀ g, Marginals (c g) (uniform (oldSlots g)) (uniform (newSlots g)))
    (nonneg : ∀ g i j, 0 ≤ c g i j)
    (envelope : ∀ g i j, 0 < c g i j → a g ≤ t g j - s g i ∧ t g j - s g i ≤ b g)
    (gap : ∀ g ∈ support, ∀ h ∉ support, b h - a g <
      Real.log (expMass (uniform (oldSlots g)) (s g)) -
        Real.log (expMass (uniform (oldSlots h)) (s h))) :
    ∀ g ∈ support, ∀ h ∉ support,
      Real.log (expMass (uniform (newSlots h)) (t h)) <
        Real.log (expMass (uniform (newSlots g)) (t g)) := by
  apply strict_cutoff support
    (fun g => Real.log (expMass (uniform (oldSlots g)) (s g)))
    (fun g => Real.log (expMass (uniform (newSlots g)) (t g))) a b _ gap
  intro g
  exact logMass_bounds (c g) (uniform (oldSlots g)) (s g) (uniform (newSlots g)) (t g)
    (marginals g) (nonneg g) (a g) (b g) (envelope g) (uniform_expMass_positive (s g))

/-- If a pair fails the strict gap test, independently allowed endpoint score shifts can
    make that pair tie or reverse. This is a worst-case statement on score envelopes. -/
theorem cutoff_endpoint_witness {G : Type*} [DecidableEq G] (old lower upper : G → ℝ)
    (g h : G) (distinct : g ≠ h) (ordered : ∀ i, lower i ≤ upper i)
    (no_gap : old g - old h ≤ upper h - lower g) :
    ∃ new : G → ℝ,
      (∀ i, lower i ≤ new i - old i ∧ new i - old i ≤ upper i) ∧ new g ≤ new h := by
  let new : G → ℝ := fun i => old i + if i = h then upper i else lower i
  refine ⟨new, ?_, ?_⟩
  · intro i
    by_cases same : i = h
    · simp only [new, same, if_pos]
      constructor <;> linarith [ordered h]
    · simp only [new, if_neg same]
      constructor <;> linarith [ordered i]
  · change old g + (if g = h then upper g else lower g) ≤ old h + (if h = h then upper h else lower h)
    rw [if_neg distinct, if_pos rfl]
    linarith

/-- Exact old and new scalar Gibbs writes lifted onto one common atom set.
    The two cost functions are free to differ and the inventory sizes need not agree. -/
theorem lifted_scalar_writes (c : I → J → ℝ) (left s value : I → ℝ) (right t value' : J → ℝ)
    (marginals : Marginals c left right) :
    (∑ i, left i * (Real.exp (s i) * value i)) / expMass left s =
      liftSum c (fun i _ => Real.exp (s i) * value i) / liftSum c (fun i _ => Real.exp (s i)) ∧
    (∑ j, right j * (Real.exp (t j) * value' j)) / expMass right t =
      liftSum c (fun _ j => Real.exp (t j) * value' j) / liftSum c (fun _ j => Real.exp (t j)) := by
  unfold expMass
  constructor
  · rw [liftSum_left c left right marginals, liftSum_left c left right marginals]
  · rw [liftSum_right c left right marginals, liftSum_right c left right marginals]

/-- A common-atom cost under the new law is an old-law exponential tilt with its own
    normalizer, even if the cost depends on both old and new occurrences. -/
theorem common_atom_tilt (c : I → J → ℝ) (left s : I → ℝ) (right t : J → ℝ)
    (marginals : Marginals c left right) (cost : I → J → ℝ)
    (old_nonzero : expMass left s ≠ 0) (new_nonzero : expMass right t ≠ 0) :
    liftSum c (fun _ j => Real.exp (t j)) = expMass right t ∧
    liftSum c (fun i j => Real.exp (t j) * cost i j) / expMass right t =
      (liftSum c (fun i j => Real.exp (s i) * (Real.exp (t j - s i) * cost i j)) / expMass left s) /
      (liftSum c (fun i j => Real.exp (s i) * Real.exp (t j - s i)) / expMass left s) := by
  have mass : liftSum c (fun _ j => Real.exp (t j)) = expMass right t :=
    liftSum_right c left right marginals (fun j => Real.exp (t j))
  have expEdit (i : I) (j : J) : Real.exp (s i) * Real.exp (t j - s i) = Real.exp (t j) := by
    rw [← Real.exp_add]
    congr 1
    ring
  constructor
  · exact mass
  simp only [← mul_assoc (Real.exp (s _)), expEdit, mass]
  field_simp

end KAM.GroupedInventoryCoupling

#print axioms KAM.GroupedInventoryCoupling.liftSum_left
#print axioms KAM.GroupedInventoryCoupling.liftSum_right
#print axioms KAM.GroupedInventoryCoupling.sum_uniform
#print axioms KAM.GroupedInventoryCoupling.uniform_expMass_positive
#print axioms KAM.GroupedInventoryCoupling.product_uniform_marginals
#print axioms KAM.GroupedInventoryCoupling.expMass_sandwich
#print axioms KAM.GroupedInventoryCoupling.logMass_bounds
#print axioms KAM.GroupedInventoryCoupling.strict_cutoff
#print axioms KAM.GroupedInventoryCoupling.cutoff_from_uniform_couplings
#print axioms KAM.GroupedInventoryCoupling.cutoff_endpoint_witness
#print axioms KAM.GroupedInventoryCoupling.lifted_scalar_writes
#print axioms KAM.GroupedInventoryCoupling.common_atom_tilt
