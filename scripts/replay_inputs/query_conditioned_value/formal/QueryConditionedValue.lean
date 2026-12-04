import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Pi
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped BigOperators

/-!
Shared query modulation of linear values commutes with a fixed weighted
read. A two-record binding fixture holds the address and key bank fixed.
-/

namespace KAM.QueryConditionedValue

def hadamard {J : Type*} (x y : J → ℝ) : J → ℝ :=
  fun j => x j * y j

/-- For this query, elementwise modulation is a linear map of the value. -/
noncomputable def diagonal {J : Type*} (h : J → ℝ) : (J → ℝ) →ₗ[ℝ] (J → ℝ) where
  toFun := hadamard h
  map_add' x y := by
    ext j
    simp only [hadamard, Pi.add_apply]
    ring
  map_smul' a x := by
    ext j
    simp only [hadamard, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    ring

/-- The common query factor h=Aq can be chosen by any map of the query.
The weighted read factors through a single pooled value. -/
theorem shared_conditioning_factors_through_pool {I J V O : Type*}
    [AddCommGroup V] [Module ℝ V] [AddCommGroup O] [Module ℝ O]
    (s : Finset I) (a : I → ℝ) (v : I → V) (h : J → ℝ)
    (B : V →ₗ[ℝ] (J → ℝ)) (U : (J → ℝ) →ₗ[ℝ] O) :
    (∑ i ∈ s, a i • U (hadamard h (B (v i)))) =
      U (hadamard h (B (∑ i ∈ s, a i • v i))) := by
  let T := U.comp ((diagonal h).comp B)
  change (∑ i ∈ s, a i • T (v i)) = T (∑ i ∈ s, a i • v i)
  simp only [map_sum, map_smul]

noncomputable def key (i : Fin 2) : ℝ := if i = 0 then 1 else -1

noncomputable def value (world : Bool) (i : Fin 2) : ℝ :=
  if world then key i else -key i

/-- Same normalized address weights in both worlds. -/
noncomputable def weight (_ : Fin 2) : ℝ := 1 / 2

noncomputable def pool (world : Bool) : ℝ :=
  ∑ i : Fin 2, weight i * value world i

noncomputable def moment (factor : Fin 2 → ℝ) (world : Bool) : ℝ :=
  ∑ i : Fin 2, weight i * (factor i * value world i)

/-- The positive-key row is the designated record. The two assignments
swap the existing payloads, leaving the pooled scalar unchanged. -/
theorem fixed_address_binding_fixture :
    (∑ i : Fin 2, weight i) = 1 ∧
    value true 0 = value false 1 ∧ value true 1 = value false 0 ∧
    pool true = 0 ∧ pool false = 0 ∧ value true 0 = 1 ∧ value false 0 = -1 := by
  norm_num [weight, value, key, pool, Fin.sum_univ_two]

/-- Any deterministic final read of the fixed query and pooled value
receives the same input for the two opposite targets. -/
theorem pooled_query_read_cannot_bind :
    ¬ ∃ read : ℝ → ℝ → ℝ, ∀ world, read 1 (pool world) = value world 0 := by
  rintro ⟨read, resolves⟩
  obtain ⟨_, _, _, pTrue, pFalse, yTrue, yFalse⟩ := fixed_address_binding_fixture
  have left := resolves true
  have right := resolves false
  rw [pTrue, yTrue] at left
  rw [pFalse, yFalse] at right
  linarith

/-- For these particular equal weights, moving an arbitrary shared
tokenwise nonlinearity ahead of the read still erases a payload permutation. -/
theorem shared_nonlinear_value_read_collides (read : ℝ → ℝ) :
    (∑ i : Fin 2, weight i * read (value true i)) =
      ∑ i : Fin 2, weight i * read (value false i) := by
  norm_num [weight, value, key, Fin.sum_univ_two]
  ring

/-- The source of recovery in the fixture is variation of the record
factor within the selected bank. Any nonzero factor difference can be
rescaled to express the target. -/
theorem record_factor_moment (factor : Fin 2 → ℝ) (world : Bool) :
    moment factor world = ((factor 0 - factor 1) / 2) * value world 0 := by
  cases world <;> norm_num [weight, value, key, moment, Fin.sum_univ_two] <;> ring

/-- Any factor using only the key magnitude is constant on these keys. -/
theorem key_norm_only_moment_collides (f : ℝ → ℝ) (world : Bool) :
    moment (fun i => f ((key i) ^ 2)) world = 0 := by
  rw [record_factor_moment]
  norm_num [key]

/-- Norm features are a separate carrier when the visible key magnitudes
differ. For alternative keys 1 and 2, a fixed scalar decodes their moment. -/
theorem differing_key_norm_moment_recovers (world : Bool) :
    (-2 / 3 : ℝ) * moment (fun i => (if i = 0 then (1 : ℝ) else 2) ^ 2) world = value world 0 := by
  rw [record_factor_moment]
  norm_num
  ring

/-- With C and B equal to scalar identity, the signed key-weighted value
moment recovers the value of the named positive-key record in both worlds. -/
theorem signed_key_moment_recovers (world : Bool) :
    moment key world = value world 0 := by
  rw [record_factor_moment]
  norm_num [key]

/-- An ordered slot representation also keeps the binding. This uses the
record positions in addition to the pooled feature. -/
theorem ordered_slot_carrier_recovers (world : Bool) :
    2 * (weight 0 * value world 0, weight 1 * value world 1).1 = value world 0 := by
  unfold weight
  ring

#print axioms shared_conditioning_factors_through_pool
#print axioms fixed_address_binding_fixture
#print axioms pooled_query_read_cannot_bind
#print axioms shared_nonlinear_value_read_collides
#print axioms record_factor_moment
#print axioms key_norm_only_moment_collides
#print axioms differing_key_norm_moment_recovers
#print axioms signed_key_moment_recovers
#print axioms ordered_slot_carrier_recovers

end KAM.QueryConditionedValue
