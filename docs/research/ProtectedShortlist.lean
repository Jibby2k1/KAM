import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Module.BigOperators
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Prod
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
### The idealized protected block read

The specification uses a finite set of selected blocks and real arithmetic. It models the
causal set of readable tokens, online softmax rescaling and the error at fixed query/key/value
states. Exact-weight statements do not require any assumptions about the router's proxies.
-/

open scoped BigOperators

namespace KAM.ProtectedShortlist

/-- Include current, preceding and first blocks, plus the admissible older shortlist. -/
def protectedBlocks (queryBlock : ℕ) (older : Finset ℕ) : Finset ℕ :=
  insert queryBlock (insert (queryBlock - 1) (insert 0 (older.filter (fun b => 0 < b ∧ b < queryBlock - 1))))

def causalTokens (queryPos blockWidth : ℕ) (blocks : Finset ℕ) : Finset ℕ :=
  (Finset.range (queryPos + 1)).filter (fun token => token / blockWidth ∈ blocks)

theorem protected_forced (queryBlock : ℕ) (older : Finset ℕ) :
    queryBlock ∈ protectedBlocks queryBlock older ∧
    queryBlock - 1 ∈ protectedBlocks queryBlock older ∧
    0 ∈ protectedBlocks queryBlock older := by
  simp [protectedBlocks]

theorem protected_budget (queryBlock : ℕ) (older : Finset ℕ) :
    (protectedBlocks queryBlock older).card ≤ older.card + 3 := by
  have h₀ := Finset.card_filter_le (s := older) (p := fun b => 0 < b ∧ b < queryBlock - 1)
  have h₁ := Finset.card_insert_le 0 (older.filter (fun b => 0 < b ∧ b < queryBlock - 1))
  have h₂ := Finset.card_insert_le (queryBlock - 1) (insert 0 (older.filter (fun b => 0 < b ∧ b < queryBlock - 1)))
  have h₃ := Finset.card_insert_le queryBlock
    (insert (queryBlock - 1) (insert 0 (older.filter (fun b => 0 < b ∧ b < queryBlock - 1))))
  unfold protectedBlocks
  omega

theorem causal_read {q width t : ℕ} {blocks : Finset ℕ}
    (h : t ∈ causalTokens q width blocks) : t ≤ q := by
  exact Nat.lt_succ_iff.mp (Finset.mem_range.mp (Finset.mem_filter.mp h).1)

theorem protected_reads_current (q width : ℕ) (older : Finset ℕ) :
    q ∈ causalTokens q width (protectedBlocks (q / width) older) := by
  simp [causalTokens, protectedBlocks]

theorem protected_reads_first {q width t : ℕ} (older : Finset ℕ)
    (visible : t ≤ q) (first : t < width) :
    t ∈ causalTokens q width (protectedBlocks (q / width) older) := by
  refine Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (Nat.lt_succ_iff.mpr visible), ?_⟩
  rw [Nat.div_eq_of_lt first]
  exact (protected_forced (q / width) older).2.2

theorem causal_mask_is_dense_of_complete {q width : ℕ} {blocks : Finset ℕ}
    (complete : ∀ t ≤ q, t / width ∈ blocks) :
    causalTokens q width blocks = Finset.range (q + 1) := by
  ext t
  constructor
  · exact fun h => (Finset.mem_filter.mp h).1
  · intro h
    exact Finset.mem_filter.mpr ⟨h, complete _ (Nat.lt_succ_iff.mp (Finset.mem_range.mp h))⟩

/-- Each query reads at most width times the number of selected blocks. -/
theorem token_budget (q width : ℕ) (blocks : Finset ℕ) (positive : 0 < width) :
    (causalTokens q width blocks).card ≤ blocks.card * width := by
  let key : ℕ → ℕ × ℕ := fun t => (t / width, t % width)
  let pairs : Finset (ℕ × ℕ) := blocks ×ˢ Finset.range width
  have hm : Set.MapsTo key (causalTokens q width blocks) pairs := by
    intro t ht
    change key t ∈ pairs
    apply Finset.mem_product.mpr
    show t / width ∈ blocks ∧ t % width ∈ Finset.range width
    exact ⟨(Finset.mem_filter.mp ht).2, Finset.mem_range.mpr (Nat.mod_lt t positive)⟩
  have hi : Set.InjOn key (causalTokens q width blocks) := by
    intro a _ b _ same
    have div : a / width = b / width := congrArg Prod.fst same
    have mod : a % width = b % width := congrArg Prod.snd same
    calc
      a = width * (a / width) + a % width := (Nat.div_add_mod a width).symm
      _ = width * (b / width) + b % width := by rw [div, mod]
      _ = b := Nat.div_add_mod b width
  calc
    (causalTokens q width blocks).card ≤ pairs.card := Finset.card_le_card_of_injOn key hm hi
    _ = blocks.card * width := by simp [pairs]

section RealAttention

variable {Index V : Type*} [SeminormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def mass (set : Finset Index) (w : Index → ℝ) : ℝ :=
  ∑ i ∈ set, w i

noncomputable def weighted (set : Finset Index) (w : Index → ℝ) (v : Index → V) : V :=
  ∑ i ∈ set, w i • v i

noncomputable def read (set : Finset Index) (w : Index → ℝ) (v : Index → V) : V :=
  (mass set w)⁻¹ • weighted set w v

theorem retained_mass_mul_read (set : Finset Index) (w : Index → ℝ) (v : Index → V)
    (hm : mass set w ≠ 0) : mass set w • read set w v = weighted set w v := by
  simp [read, smul_smul, hm]

/-- The exact error is the omitted weighted residual around the retained readout. -/
theorem omitted_residual [DecidableEq Index] (full keep : Finset Index) (w : Index → ℝ) (v : Index → V)
    (subset : keep ⊆ full) (normalized : mass full w = 1) (hm : mass keep w ≠ 0) :
    read full w v - read keep w v =
      ∑ i ∈ full \ keep, w i • (v i - read keep w v) := by
  let a := read keep w v
  have hmass : mass (full \ keep) w + mass keep w = 1 := by
    unfold mass
    rw [Finset.sum_sdiff subset]
    exact normalized
  have hvalue : weighted (full \ keep) w v + weighted keep w v = weighted full w v := by
    unfold weighted
    exact Finset.sum_sdiff subset
  have hscaled : mass keep w • a = weighted keep w v := retained_mass_mul_read keep w v hm
  have hfull : read full w v = weighted full w v := by simp [read, normalized]
  change read full w v - a = _
  calc
    read full w v - a = weighted (full \ keep) w v + mass keep w • a - a := by
      rw [hfull, ← hvalue, hscaled]
    _ = weighted (full \ keep) w v - mass (full \ keep) w • a := by
      have hpartition : mass (full \ keep) w • a + mass keep w • a = a := by
        rw [← add_smul, hmass, one_smul]
      calc
        _ = weighted (full \ keep) w v + mass keep w • a -
            (mass (full \ keep) w • a + mass keep w • a) :=
          congrArg (fun x => weighted (full \ keep) w v + mass keep w • a - x) hpartition.symm
        _ = _ := by abel
    _ = ∑ i ∈ full \ keep, w i • (v i - a) := by
      simp only [weighted, mass, Finset.sum_smul, smul_sub, Finset.sum_sub_distrib]

theorem omitted_error_radius [DecidableEq Index] (full keep : Finset Index) (w : Index → ℝ) (v : Index → V)
    (subset : keep ⊆ full) (normalized : mass full w = 1) (hm : mass keep w ≠ 0)
    (positive : ∀ i ∈ full \ keep, 0 ≤ w i) (radius : ℝ)
    (bounded : ∀ i ∈ full \ keep, ‖v i - read keep w v‖ ≤ radius) :
    ‖read full w v - read keep w v‖ ≤ mass (full \ keep) w * radius := by
  rw [omitted_residual full keep w v subset normalized hm]
  calc
    ‖∑ i ∈ full \ keep, w i • (v i - read keep w v)‖ ≤
        ∑ i ∈ full \ keep, ‖w i • (v i - read keep w v)‖ := norm_sum_le _ _
    _ ≤ ∑ i ∈ full \ keep, w i * radius := by
      apply Finset.sum_le_sum
      intro i hi
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (positive i hi)]
      exact mul_le_mul_of_nonneg_left (bounded i hi) (positive i hi)
    _ = _ := by simp only [mass, Finset.sum_mul]

/-- A pivot change scales the exact online-softmax denominator by one common factor. -/
theorem pivot_mass (set : Finset Index) (score : Index → ℝ) (old new : ℝ) :
    mass set (fun i => Real.exp (score i - new)) =
      Real.exp (old - new) * mass set (fun i => Real.exp (score i - old)) := by
  unfold mass
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  have add_delta : score i - new = (old - new) + (score i - old) := by ring
  change Real.exp (score i - new) = Real.exp (old - new) * Real.exp (score i - old)
  rw [add_delta, Real.exp_add]

/-- The value numerator uses the same pivot factor as the denominator. -/
theorem pivot_weighted (set : Finset Index) (score : Index → ℝ) (v : Index → V) (old new : ℝ) :
    weighted set (fun i => Real.exp (score i - new)) v =
      Real.exp (old - new) • weighted set (fun i => Real.exp (score i - old)) v := by
  unfold weighted
  rw [Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro i _
  have add_delta : score i - new = (old - new) + (score i - old) := by ring
  rw [smul_smul]
  change Real.exp (score i - new) • v i = (Real.exp (old - new) * Real.exp (score i - old)) • v i
  rw [add_delta, Real.exp_add]

/-- Append a disjoint block and update both online-softmax accumulators in real arithmetic. -/
theorem online_softmax_append [DecidableEq Index] (past block : Finset Index) (disjoint : Disjoint past block)
    (score : Index → ℝ) (v : Index → V) (old new : ℝ) :
    mass (past ∪ block) (fun i => Real.exp (score i - new)) =
      Real.exp (old - new) * mass past (fun i => Real.exp (score i - old)) +
        mass block (fun i => Real.exp (score i - new)) ∧
    weighted (past ∪ block) (fun i => Real.exp (score i - new)) v =
      Real.exp (old - new) • weighted past (fun i => Real.exp (score i - old)) v +
        weighted block (fun i => Real.exp (score i - new)) v := by
  constructor
  · conv_lhs => unfold mass; rw [Finset.sum_union disjoint]
    exact congrArg (fun x => x + mass block (fun i => Real.exp (score i - new))) (pivot_mass past score old new)
  · conv_lhs => unfold weighted; rw [Finset.sum_union disjoint]
    exact congrArg (fun x => x + weighted block (fun i => Real.exp (score i - new)) v)
      (pivot_weighted past score v old new)

/-- A valid finite row with at least one key has a positive exponential denominator. -/
theorem exponential_mass_positive (set : Finset Index) (nonempty : set.Nonempty)
    (score : Index → ℝ) (pivot : ℝ) : 0 < mass set (fun i => Real.exp (score i - pivot)) := by
  unfold mass
  exact Finset.sum_pos (fun i _ => Real.exp_pos (score i - pivot)) nonempty

/-- The final normalized read is independent of the real-arithmetic pivot. -/
theorem online_softmax_read_invariant (set : Finset Index) (nonempty : set.Nonempty)
    (score : Index → ℝ) (v : Index → V) (old new : ℝ) :
    read set (fun i => Real.exp (score i - new)) v = read set (fun i => Real.exp (score i - old)) v := by
  have hα : Real.exp (old - new) ≠ 0 := (Real.exp_pos _).ne'
  have hz : mass set (fun i => Real.exp (score i - old)) ≠ 0 :=
    (exponential_mass_positive set nonempty score old).ne'
  have cancel : (Real.exp (old - new) * mass set (fun i => Real.exp (score i - old)))⁻¹ *
      Real.exp (old - new) = (mass set (fun i => Real.exp (score i - old)))⁻¹ := by
    field_simp [hα, hz]
  unfold read
  rw [pivot_mass set score old new, pivot_weighted set score v old new, smul_smul, cancel]

/-- Separate perturbations of the value numerator and denominator after normalization. -/
theorem final_normalization_error (numerator approximate : V) (z z' : ℝ) (nonneg : 0 ≤ z') :
    ‖z⁻¹ • numerator - (z')⁻¹ • approximate‖ ≤
      |z⁻¹ - (z')⁻¹| * ‖numerator‖ + (z')⁻¹ * ‖numerator - approximate‖ := by
  have split : z⁻¹ • numerator - (z')⁻¹ • approximate =
      (z⁻¹ - (z')⁻¹) • numerator + (z')⁻¹ • (numerator - approximate) := by
    rw [sub_smul, smul_sub]
    abel
  rw [split]
  apply (norm_add_le _ _).trans_eq
  simp only [norm_smul, Real.norm_eq_abs]
  rw [abs_of_nonneg (inv_nonneg.mpr nonneg)]

/-- If the effective normalized coefficients change, their L1 error bounds the value error. -/
theorem normalized_weight_error (set : Finset Index) (w w' : Index → ℝ) (v : Index → V)
    (total : mass set w = 1) (total' : mass set w' = 1) (radius : ℝ)
    (values : ∀ i ∈ set, ‖v i‖ ≤ radius) :
    ‖read set w v - read set w' v‖ ≤ (∑ i ∈ set, |w i - w' i|) * radius := by
  simp only [read, total, total', inv_one, one_smul]
  have decomposition : weighted set w v - weighted set w' v = ∑ i ∈ set, (w i - w' i) • v i := by
    simp [weighted, sub_smul, Finset.sum_sub_distrib]
  rw [decomposition]
  calc
    ‖∑ i ∈ set, (w i - w' i) • v i‖ ≤ ∑ i ∈ set, ‖(w i - w' i) • v i‖ := norm_sum_le _ _
    _ ≤ ∑ i ∈ set, |w i - w' i| * radius := by
      apply Finset.sum_le_sum
      intro i hi
      rw [norm_smul, Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_left (values i hi) (abs_nonneg _)
    _ = _ := by rw [Finset.sum_mul]

end RealAttention

section LayerDrift

variable {V : Type*} [SeminormedAddCommGroup V]

/-- A local approximation error and a layer Lipschitz bound propagate additively. -/
theorem layer_error_step (f g : V → V) (x y : V) (L δ : ℝ)
    (smooth : ‖f x - f y‖ ≤ L * ‖x - y‖) (local_error : ‖f y - g y‖ ≤ δ) :
    ‖f x - g y‖ ≤ L * ‖x - y‖ + δ := by
  have split : f x - g y = (f x - f y) + (f y - g y) := by abel
  rw [split]
  exact (norm_add_le _ _).trans (add_le_add smooth local_error)

/-- Inductively compose checked layer bounds along two executions. -/
theorem layer_error_chain (dense sparse : ℕ → V) (L δ bound : ℕ → ℝ)
    (positive : ∀ n, 0 ≤ L n) (initial : ‖dense 0 - sparse 0‖ ≤ bound 0)
    (step : ∀ n, ‖dense (n + 1) - sparse (n + 1)‖ ≤ L n * ‖dense n - sparse n‖ + δ n)
    (budget : ∀ n, L n * bound n + δ n ≤ bound (n + 1)) :
    ∀ n, ‖dense n - sparse n‖ ≤ bound n := by
  intro n
  induction n with
  | zero => exact initial
  | succ n ih =>
      exact (step n).trans ((add_le_add_right (mul_le_mul_of_nonneg_left ih (positive n)) (δ n)).trans (budget n))

end LayerDrift

end KAM.ProtectedShortlist
