import PositiveRankOneLogistic
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Inv

open scoped BigOperators

namespace KAM.MatchedNegativeSwitch

open KAM.PositiveRankOneLogistic (loss logisticPush logistic_derivative)

variable {A B I : Type*}

def dyad (q : A → ℝ) (k : B → ℝ) : Matrix A B ℝ := Matrix.vecMulVec q k

def feature (q : A → ℝ) (gold rival : B → ℝ) : Matrix A B ℝ :=
  dyad q (gold-rival)

def pairing [Fintype A] [Fintype B] (x y : Matrix A B ℝ) : ℝ :=
  ∑ a, ∑ b, x a b * y a b

def gram [Fintype A] (x y : A → ℝ) : ℝ := ∑ a, x a * y a

/-- Test of one shared-score dyad against another factorizes into two alignments. -/
theorem pairing_dyads [Fintype A] [Fintype B] (q u : A → ℝ) (k v : B → ℝ) :
    pairing (dyad q k) (dyad u v) = gram q u * gram k v := by
  unfold pairing gram dyad Matrix.vecMulVec
  simp only [Matrix.of_apply]
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro a _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro b _
  ring

noncomputable def gradient [Fintype I] (z : I → Matrix A B ℝ) (m : I → ℝ) : Matrix A B ℝ :=
  Matrix.of fun a b => ∑ i, -logisticPush (m i) * z i a b

noncomputable def objective [Fintype A] [Fintype B] [Fintype I]
    (z : I → Matrix A B ℝ) (offset : I → ℝ) (w : Matrix A B ℝ) : ℝ :=
  ∑ i, loss (offset i + pairing (z i) w)

private theorem pairing_add_smul [Fintype A] [Fintype B]
    (z w d : Matrix A B ℝ) (t : ℝ) :
    pairing z (w+t • d) = pairing z w + t*pairing z d := by
  unfold pairing
  simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, mul_add,
    Finset.sum_add_distrib, Finset.mul_sum]
  congr 1
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro b _
  ring

private theorem pairing_gradient [Fintype A] [Fintype B] [Fintype I]
    (z : I → Matrix A B ℝ) (m : I → ℝ) (d : Matrix A B ℝ) :
    pairing (gradient z m) d = ∑ i, -logisticPush (m i) * pairing (z i) d := by
  unfold pairing gradient
  simp only [Matrix.of_apply, Finset.sum_mul, Finset.mul_sum]
  calc
    (∑ a, ∑ b, ∑ i, -logisticPush (m i) * z i a b * d a b) =
        ∑ a, ∑ i, ∑ b, -logisticPush (m i) * z i a b * d a b := by
      apply Finset.sum_congr rfl
      intro a _
      exact Finset.sum_comm
    _ = ∑ i, ∑ a, ∑ b, -logisticPush (m i) * z i a b * d a b := Finset.sum_comm
    _ = _ := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro a _
      apply Finset.sum_congr rfl
      intro b _
      ring

/-- Actual directional derivative of pairwise logistic loss at any residual and fixed baseline. -/
theorem objective_directional [Fintype A] [Fintype B] [Fintype I]
    (z : I → Matrix A B ℝ) (offset : I → ℝ) (w d : Matrix A B ℝ) :
    HasDerivAt (fun t : ℝ => objective z offset (w+t • d))
      (pairing (gradient z (fun i => offset i + pairing (z i) w)) d) 0 := by
  rw [pairing_gradient]
  unfold objective
  apply HasDerivAt.fun_sum
  intro i _
  let m := offset i + pairing (z i) w
  have slope : HasDerivAt (fun t : ℝ => m+t*pairing (z i) d) (pairing (z i) d) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (pairing (z i) d)).const_add m
  have affine : (fun t : ℝ => offset i + pairing (z i) (w+t • d)) =
      fun t : ℝ => m+t*pairing (z i) d := by
    funext t
    rw [pairing_add_smul]
    unfold m
    ring
  change HasDerivAt (fun t : ℝ => loss (offset i + pairing (z i) (w+t • d)))
    (-logisticPush m * pairing (z i) d) 0
  have outer : HasDerivAt loss (-logisticPush m) (m+0*pairing (z i) d) := by
    simpa using logistic_derivative m
  convert outer.comp 0 slope using 1
  rw [← affine]
  rfl

/-- At zero offsets and residual, even the whole scalar training loss agrees at equal row count. -/
theorem zero_loss [Fintype A] [Fintype B] [Fintype I] (z : I → Matrix A B ℝ) :
    objective z (fun _ => 0) 0 = (Fintype.card I : ℝ)*Real.log 2 := by
  simp [objective, pairing, loss, nsmul_eq_mul]
  norm_num

/-- Query/positive exposure is held rowwise. The rival marginal agrees under every test function. -/
theorem rival_marginal [Fintype I] (σ : Equiv.Perm I) {K : Type*}
    (rival : I → K) (count : K → ℝ) :
    ∑ i, count (rival (σ i)) = ∑ i, count (rival i) := by
  exact Equiv.sum_comp σ (fun i => count (rival i))

noncomputable def force [Fintype I] (q : I → A → ℝ) (r : I → B → ℝ) (σ : Equiv.Perm I) :
    Matrix A B ℝ :=
  Matrix.of fun a b => ∑ i, q i a * (r i b-r (σ i) b)

/-- Matching the two responsibilities within each query cancels its positive-key term. -/
theorem matched_responsibility_switch [Fintype I] (q : I → A → ℝ) (g r : I → B → ℝ)
    (σ : Equiv.Perm I) (m : I → ℝ) :
    gradient (fun i => feature (q i) (g i) (r i)) m -
      gradient (fun i => feature (q i) (g i) (r (σ i))) m =
      force (fun i a => logisticPush (m i)*q i a) r σ := by
  ext a b
  simp only [Matrix.sub_apply, gradient, force, Matrix.of_apply, ← Finset.sum_sub_distrib,
    feature, dyad, Matrix.vecMulVec_apply, Pi.sub_apply]
  apply Finset.sum_congr rfl
  intro i _
  ring

private theorem logisticPush_zero : logisticPush 0 = 1/2 := by
  norm_num [logisticPush]

/-- At zero residual and zero baseline offset, the entire difference is a cross-incidence moment. -/
theorem zero_offset_switch [Fintype I] (q : I → A → ℝ) (g r : I → B → ℝ)
    (σ : Equiv.Perm I) :
    gradient (fun i => feature (q i) (g i) (r i)) (fun _ => 0) -
      gradient (fun i => feature (q i) (g i) (r (σ i))) (fun _ => 0) =
      (1/2 : ℝ) • force q r σ := by
  rw [matched_responsibility_switch]
  ext a b
  simp only [force, Matrix.smul_apply, smul_eq_mul, Matrix.of_apply, Finset.mul_sum, logisticPush_zero]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- A 2×2 switch yields exactly one query contrast times one rival contrast. -/
theorem two_switch (q₁ q₂ : A → ℝ) (g₁ g₂ r s : B → ℝ) :
    gradient (fun v : Bool => if v then feature q₂ g₂ s else feature q₁ g₁ r) (fun _ => 0) -
      gradient (fun v : Bool => if v then feature q₂ g₂ r else feature q₁ g₁ s) (fun _ => 0) =
      dyad (fun a => (q₁ a-q₂ a)/2) (r-s) := by
  ext a b
  simp [gradient, feature, dyad, Matrix.vecMulVec_apply, logisticPush_zero]
  ring

theorem two_switch_rank [Fintype A] [Fintype B]
    (q₁ q₂ : A → ℝ) (g₁ g₂ r s : B → ℝ) :
    (gradient (fun v : Bool => if v then feature q₂ g₂ s else feature q₁ g₁ r) (fun _ => 0) -
      gradient (fun v : Bool => if v then feature q₂ g₂ r else feature q₁ g₁ s) (fun _ => 0)).rank ≤ 1 := by
  rw [two_switch]
  exact Matrix.rank_vecMulVec_le _ _

/-- Either orthogonality is sufficient, and necessary in union, for a held gradient tie. -/
theorem held_switch_iff [Fintype A] [Fintype B]
    (q₁ q₂ qHeld : A → ℝ) (r s kHeld : B → ℝ) :
    pairing (dyad (fun a => (q₁ a-q₂ a)/2) (r-s)) (dyad qHeld kHeld) = 0 ↔
      gram (q₁-q₂) qHeld = 0 ∨ gram (r-s) kHeld = 0 := by
  rw [pairing_dyads, mul_eq_zero]
  have first : gram (fun a => (q₁ a-q₂ a)/2) qHeld = gram (q₁-q₂) qHeld / 2 := by
    unfold gram
    rw [div_eq_mul_inv, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro a _
    simp only [Pi.sub_apply]
    ring
  rw [first]
  simp

/-- Subtracting any one query anchor leaves the permuted cross-moment unchanged. -/
theorem anchor_cancellation [Fintype I] (q : I → A → ℝ) (k : I → B → ℝ) (σ : Equiv.Perm I)
    (anchor : A → ℝ) : force q k σ = force (fun i a => q i a-anchor a) k σ := by
  ext a b
  have same : (∑ i, k i b) = ∑ i, k (σ i) b := (Equiv.sum_comp σ (fun i => k i b)).symm
  simp only [force, Matrix.of_apply, sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [same, sub_self, mul_zero, sub_zero]

/-- Removing one vanishing anchor term explicitly factors a permutation over one fewer dimension. -/
theorem force_rank_sub_one [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
    (q : I → A → ℝ) (k : I → B → ℝ) (σ : Equiv.Perm I) (anchor : I) :
    (force q k σ).rank ≤ Fintype.card I - 1 := by
  let X : Matrix A {i : I // i ≠ anchor} ℝ := Matrix.of fun a i => q i a-q anchor a
  let Y : Matrix {i : I // i ≠ anchor} B ℝ := Matrix.of fun i b => k i b-k (σ i) b
  have hCard : Fintype.card {i : I // i ≠ anchor} = Fintype.card I - 1 := by
    rw [Fintype.card_of_subtype (Finset.univ.erase anchor) (by simp), Finset.card_erase_of_mem (Finset.mem_univ _),
      Finset.card_univ]
  have factored : force q k σ = X*Y := by
    rw [anchor_cancellation q k σ (q anchor)]
    ext a b
    simp only [force, Matrix.of_apply, Matrix.mul_apply, X, Y]
    let f : I → ℝ := fun i => (q i a-q anchor a)*(k i b-k (σ i) b)
    change (∑ i, f i) = ∑ i : {i : I // i ≠ anchor}, f i
    rw [← Finset.sum_subtype (Finset.univ.erase anchor) (by simp) f]
    have hTerm : f anchor = 0 := by simp [f]
    simpa only [hTerm, add_zero] using
      (Finset.sum_erase_add Finset.univ f (Finset.mem_univ anchor)).symm
  rw [factored, ← hCard]
  exact (Matrix.rank_mul_le_left X Y).trans (Matrix.rank_le_card_width X)

/-- A query anchor may be chosen independently on each permutation-invariant block. -/
theorem block_anchor_cancellation [Fintype I] {C : Type*} (q : I → A → ℝ) (k : I → B → ℝ)
    (σ : Equiv.Perm I) (block : I → C) (stable : ∀ i, block (σ i)=block i)
    (anchor : C → A → ℝ) :
    force q k σ = force (fun i a => q i a-anchor (block i) a) k σ := by
  ext a b
  have same : (∑ i, anchor (block i) a * k i b) = ∑ i, anchor (block i) a * k (σ i) b := by
    calc
      _ = ∑ i, anchor (block (σ i)) a * k (σ i) b :=
        (Equiv.sum_comp σ (fun i => anchor (block i) a * k i b)).symm
      _ = _ := by simp only [stable]
  simp only [force, Matrix.of_apply, sub_mul, mul_sub, Finset.sum_sub_distrib]
  rw [same]
  ring

/-- An invariant block contributes at most its number of occurrences minus one to the rank. -/
theorem force_rank_block_bound [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
    {C : Type*} [Fintype C] (q : I → A → ℝ) (k : I → B → ℝ)
    (σ : Equiv.Perm I) (block : I → C) (stable : ∀ i, block (σ i)=block i)
    (anchor : C → I) (hits : ∀ c, block (anchor c)=c) :
    (force q k σ).rank ≤ Fintype.card I - Fintype.card C := by
  let rest : Finset I := Finset.univ \ Finset.univ.image anchor
  let X : Matrix A {i : I // i ∈ rest} ℝ := Matrix.of fun a i => q i a-q (anchor (block i)) a
  let Y : Matrix {i : I // i ∈ rest} B ℝ := Matrix.of fun i b => k i b-k (σ i) b
  have injective : Function.Injective anchor := fun x y eq => by simpa [hits] using congrArg block eq
  have card : Fintype.card {i : I // i ∈ rest} = Fintype.card I - Fintype.card C := by
    rw [Fintype.card_of_subtype rest (fun _ => Iff.rfl)]
    unfold rest
    rw [Finset.card_sdiff (Finset.subset_univ _), Finset.card_image_of_injective _ injective]
    simp
  have factored : force q k σ = X*Y := by
    rw [block_anchor_cancellation q k σ block stable (fun c => q (anchor c))]
    ext a b
    simp only [force, Matrix.of_apply, Matrix.mul_apply, X, Y]
    let f : I → ℝ := fun i => (q i a-q (anchor (block i)) a)*(k i b-k (σ i) b)
    change (∑ i, f i) = ∑ i : {i : I // i ∈ rest}, f i
    rw [← Finset.sum_subtype rest (fun _ => Iff.rfl) f]
    symm
    apply Finset.sum_subset (Finset.subset_univ _)
    intro i _ outside
    have inImage : i ∈ (Finset.univ : Finset C).image anchor := by
      by_contra notImage
      exact outside (Finset.mem_sdiff.mpr ⟨Finset.mem_univ _, notImage⟩)
    obtain ⟨c, _, rfl⟩ := Finset.mem_image.mp inImage
    simp [f, hits]
  rw [factored, ← card]
  exact (Matrix.rank_mul_le_left X Y).trans (Matrix.rank_le_card_width X)

/-- Unequal responsibilities keep an additional gold-key term. -/
theorem unequal_responsibility_coordinate (qa g r s m n : ℝ) :
    -logisticPush m * (qa*(g-r)) - -logisticPush n * (qa*(g-s)) =
      qa * (logisticPush m*r - logisticPush n*s + (logisticPush n-logisticPush m)*g) := by
  ring


/-- The probability responsibility has bounded slope everywhere. -/
theorem responsibility_derivative (t : ℝ) :
    HasDerivAt logisticPush (-(logisticPush t * (1-logisticPush t))) t := by
  have hd : 1+Real.exp t ≠ 0 := by linarith [Real.exp_pos t]
  have d := (hasDerivAt_const t (1 : ℝ)).div ((Real.hasDerivAt_exp t).const_add 1) hd
  convert d using 1
  unfold logisticPush
  field_simp [hd]
  ring

theorem responsibility_lipschitz (x y : ℝ) :
    |logisticPush y-logisticPush x| ≤ (1/4) * |y-x| := by
  have standard := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := logisticPush) (f' := fun t => -(logisticPush t * (1-logisticPush t)))
    (s := Set.univ) (x := x) (y := y) (C := 1/4)
    (fun t _ => (responsibility_derivative t).hasDerivWithinAt)
    (by
      intro t _
      have h₀ := KAM.PositiveRankOneLogistic.logisticPush_pos t
      have h₁ : logisticPush t < 1 := by
        unfold logisticPush
        exact (div_lt_iff₀ (by linarith [Real.exp_pos t])).mpr (by linarith [Real.exp_pos t])
      rw [Real.norm_eq_abs, abs_neg, abs_of_nonneg (mul_nonneg h₀.le (by linarith))]
      nlinarith [sq_nonneg (logisticPush t - 1/2)])
    (convex_univ : Convex ℝ (Set.univ : Set ℝ)) (Set.mem_univ x) (Set.mem_univ y)
  simpa only [Real.norm_eq_abs] using standard

/-- A coordinate or held linear functional obeys the same responsibility perturbation bound. -/
theorem offset_correction_bound (marginA marginB featureA featureB : ℝ) :
    |(-logisticPush marginA * featureA + logisticPush marginB * featureB) -
      (-(1/2)*featureA+(1/2)*featureB)| ≤
      (1/4)*(|marginA| * |featureA|+|marginB| * |featureB|) := by
  have first : |1/2-logisticPush marginA| ≤ (1/4)*|marginA| := by
    simpa only [logisticPush_zero, zero_sub, abs_neg] using responsibility_lipschitz marginA 0
  have second : |logisticPush marginB-1/2| ≤ (1/4)*|marginB| := by
    simpa only [logisticPush_zero, sub_zero] using responsibility_lipschitz 0 marginB
  rw [show (-logisticPush marginA * featureA + logisticPush marginB * featureB) -
        (-(1/2)*featureA+(1/2)*featureB) =
      (1/2-logisticPush marginA)*featureA+(logisticPush marginB-1/2)*featureB by ring]
  calc
    _ ≤ |(1/2-logisticPush marginA)*featureA|+|(logisticPush marginB-1/2)*featureB| := abs_add_le _ _
    _ ≤ (1/4)*|marginA| * |featureA|+(1/4)*|marginB| * |featureB| := by
      simp only [abs_mul]
      exact add_le_add (mul_le_mul_of_nonneg_right first (abs_nonneg _))
        (mul_le_mul_of_nonneg_right second (abs_nonneg _))
    _ = _ := by ring

private def q0 : Fin 2 → ℝ := ![1,0]
private def q1 : Fin 2 → ℝ := ![0,1]
private def gold0 : Fin 2 → ℝ := ![1,1]
private def gold1 : Fin 2 → ℝ := ![-1,-1]

private def matchA (i : Bool) : Matrix (Fin 2) (Fin 2) ℝ :=
  if i then feature q1 gold1 q1 else feature q0 gold0 q0
private def matchB (i : Bool) : Matrix (Fin 2) (Fin 2) ℝ :=
  if i then feature q1 gold1 q0 else feature q0 gold0 q1

private def queryDifference : Matrix (Fin 2) (Fin 2) ℝ := dyad (q0-q1) (q0-q1)

/-- Identical initialized loss and exposure can give opposite held first SGD steps. -/
theorem opposite_held_gradients :
    pairing (gradient matchA (fun _ => 0)) queryDifference = 1 ∧
    pairing (gradient matchB (fun _ => 0)) queryDifference = -1 := by
  norm_num [pairing, gradient, matchA, matchB, queryDifference, dyad, feature,
    Matrix.vecMulVec_apply, logisticPush_zero, Fin.sum_univ_two, q0, q1, gold0, gold1]

private noncomputable def stock : Matrix (Fin 2) (Fin 2) ℝ := !![Real.log 2,0;0,0]

/-- Unequal rival-specific margins from the same stock scorer can make a 2-switch rank two. -/
theorem unequal_offsets_determinant :
    (gradient matchA (fun i => pairing (matchA i) stock) -
      gradient matchB (fun i => pairing (matchB i) stock)).det = -(1/12) := by
  norm_num [Matrix.det_fin_two, pairing, gradient, matchA, matchB, stock, dyad, feature,
    Matrix.vecMulVec_apply, logisticPush, Fin.sum_univ_two, q0, q1, gold0, gold1,
    Real.exp_log]


theorem unequal_offsets_rank_two :
    (gradient matchA (fun i => pairing (matchA i) stock) -
      gradient matchB (fun i => pairing (matchB i) stock)).rank = 2 := by
  let d := gradient matchA (fun i => pairing (matchA i) stock) -
    gradient matchB (fun i => pairing (matchB i) stock)
  have h : IsUnit d.det := by
    apply isUnit_iff_ne_zero.mpr
    dsimp only [d]
    rw [unequal_offsets_determinant]
    norm_num
  simpa [d] using Matrix.rank_of_isUnit d ((d.isUnit_iff_isUnit_det).mpr h)

end KAM.MatchedNegativeSwitch
