import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A finite-dimensional, uncentered Procrustes certificate with row vectors. -/
namespace Alignment
noncomputable section
open Real

variable {D N : Type*} [Fintype D] [Fintype N]
def dot (x y : D → ℝ) := ∑ i, x i * y i
def act (T : D → D → ℝ) (x : D → ℝ) (j : D) := ∑ i, x i * T i j
def isometry (T : D → D → ℝ) := ∀ x, dot (act T x) (act T x) = dot x x
def err (x y : D → ℝ) := ∑ j, (x j - y j)^2
def cost (X Y : N → D → ℝ) (T : D → D → ℝ) := ∑ n, err (act T (X n)) (Y n)
def cross (X Y : N → D → ℝ) (i j : D) := ∑ n, X n i * Y n j
def score (X Y : N → D → ℝ) (T : D → D → ℝ) :=
  ∑ n, dot (act T (X n)) (Y n)

theorem expand (x y : D → ℝ) :
    err x y = dot x x + dot y y - 2 * dot x y := by
  unfold err dot
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro j _
  ring

theorem cost_score (X Y : N → D → ℝ) {T : D → D → ℝ} (ht : isometry T) :
    cost X Y T = (∑ n, (dot (X n) (X n) + dot (Y n) (Y n))) - 2 * score X Y T := by
  unfold isometry at ht
  simp only [cost, score, expand, ht, Finset.sum_sub_distrib, Finset.mul_sum]

theorem score_cross (X Y : N → D → ℝ) (T : D → D → ℝ) :
    score X Y T = ∑ j, ∑ i, cross X Y i j * T i j := by
  unfold score dot
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  simp only [act, cross, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro n _
  ring

/-- U k and V k are the kth left and right singular vectors (columns in standard SVD notation). -/
def factor (X Y : N → D → ℝ) (U V : D → D → ℝ) (s : D → ℝ) :=
  ∀ i j, cross X Y i j = ∑ k, s k * U k i * V k j

theorem score_factor {X Y : N → D → ℝ} {U V : D → D → ℝ} {s : D → ℝ}
    (h : factor X Y U V s) (T : D → D → ℝ) :
    score X Y T = ∑ k, s k * dot (act T (U k)) (V k) := by
  unfold factor at h
  rw [score_cross]
  simp only [h, dot, act, Finset.sum_mul, Finset.mul_sum]
  conv => rhs; rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem hit_score {X Y : N → D → ℝ} {U V Q : D → D → ℝ} {s : D → ℝ}
    (h : factor X Y U V s) (hv : ∀ k, dot (V k) (V k) = 1)
    (hit : ∀ k, act Q (U k) = V k) : score X Y Q = ∑ k, s k := by
  simp only [score_factor h, hit, hv, mul_one]

theorem gap {X Y : N → D → ℝ} {U V Q T : D → D → ℝ} {s : D → ℝ}
    (h : factor X Y U V s) (hq : isometry Q) (ht : isometry T)
    (hit : ∀ k, act Q (U k) = V k) :
    cost X Y T - cost X Y Q = ∑ k, s k * err (act T (U k)) (V k) := by
  have he (k : D) : dot (U k) (U k) = dot (V k) (V k) := by
    rw [← hq (U k), hit]
  rw [cost_score X Y ht, cost_score X Y hq, score_factor h, score_factor h]
  unfold isometry at ht
  simp only [expand, ht, he, hit, mul_sub, mul_add, Finset.sum_sub_distrib,
    Finset.sum_add_distrib]
  simp only [show ∀ a b : ℝ, a * (2*b) = 2*(a*b) by intros; ring, ← Finset.mul_sum]
  ring

theorem optimal {X Y : N → D → ℝ} {U V Q : D → D → ℝ} {s : D → ℝ}
    (h : factor X Y U V s) (hs : ∀ k, 0 ≤ s k) (hq : isometry Q)
    (hit : ∀ k, act Q (U k) = V k) (T : D → D → ℝ) (ht : isometry T) :
    cost X Y Q ≤ cost X Y T := by
  rw [← sub_nonneg, gap h hq ht hit]
  exact Finset.sum_nonneg (fun k _ => mul_nonneg (hs k)
    (Finset.sum_nonneg (fun _ _ => sq_nonneg _)))

def procrustes (U V : D → D → ℝ) (i j : D) := ∑ k, U k i * V k j

theorem uv_hit [DecidableEq D] {U V : D → D → ℝ}
    (hu : ∀ i k, dot (U i) (U k) = if i = k then 1 else 0) (i : D) :
    act (procrustes U V) (U i) = V i := by
  funext j
  have h : act (procrustes U V) (U i) j = ∑ k, dot (U i) (U k) * V k j := by
    simp only [act, procrustes, Finset.mul_sum, dot, Finset.sum_mul, mul_assoc]
    rw [Finset.sum_comm]
  rw [h]
  simp [hu]

theorem upper {X Y : N → D → ℝ} {U V T : D → D → ℝ} {s : D → ℝ}
    (h : factor X Y U V s) (hs : ∀ k, 0 ≤ s k)
    (hu : ∀ k, dot (U k) (U k) = 1) (hv : ∀ k, dot (V k) (V k) = 1)
    (ht : isometry T) : score X Y T ≤ ∑ k, s k := by
  rw [score_factor h]
  apply Finset.sum_le_sum
  intro k _
  have e : 0 ≤ err (act T (U k)) (V k) := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  rw [expand, ht, hu, hv] at e
  exact mul_le_of_le_one_right (hs k) (by linarith)

/-- A suboptimal trace by at most ε costs at most 2ε in sum of squares, for exact isometries. -/
theorem tolerance {X Y : N → D → ℝ} {U V T Q : D → D → ℝ} {s : D → ℝ} {ε : ℝ}
    (h : factor X Y U V s) (hs : ∀ k, 0 ≤ s k)
    (hu : ∀ k, dot (U k) (U k) = 1) (hv : ∀ k, dot (V k) (V k) = 1)
    (ht : isometry T) (hq : isometry Q) (near : (∑ k, s k) - ε ≤ score X Y Q) :
    cost X Y Q ≤ cost X Y T + 2 * ε := by
  rw [cost_score X Y hq, cost_score X Y ht]
  linarith [upper h hs hu hv ht]

/-- One coordinate and one example. The fixed binary decoder gives the true token
    logit 2 and the competing token logit equal to the coordinate. -/
def scalar (a : ℝ) : Unit → Unit → ℝ := fun _ _ => a
def nll (x : ℝ) := log (exp 2 + exp x) - 2

theorem reflection :
    isometry (scalar (-1)) ∧ isometry (scalar 1) ∧
    cost (scalar (-1)) (scalar 1) (scalar (-1)) = 0 ∧
    cost (scalar (-1)) (scalar 1) (scalar 1) = 4 ∧
    nll (act (scalar 1) (scalar (-1) ()) ()) <
      nll (act (scalar (-1)) (scalar (-1) ()) ()) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro x
    simp [dot, act, scalar]
  · intro x
    simp [dot, act, scalar]
  · simp [cost, err, act, scalar]
  · norm_num [cost, err, act, scalar]
  · simp only [nll, sub_lt_sub_iff_right]
    apply log_lt_log (add_pos (exp_pos _) (exp_pos _))
    apply add_lt_add_left
    rw [exp_lt_exp]
    norm_num [act, scalar]

theorem iso_rows [DecidableEq D] {T : D → D → ℝ}
    (h : ∀ i j, dot (T i) (T j) = if i = j then 1 else 0) : isometry T := by
  intro x
  have e : dot (act T x) (act T x) = ∑ i, ∑ j, x i * x j * dot (T i) (T j) := by
    simp only [dot, act, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro j _
    apply Finset.sum_congr rfl
    intro k _
    ring
  rw [e]
  simp only [h]
  simp [dot, mul_ite]

theorem uv_isometry [DecidableEq D] {U V : D → D → ℝ}
    (hu : ∀ i j, dot (fun k => U k i) (fun k => U k j) = if i = j then 1 else 0)
    (hv : ∀ i j, dot (V i) (V j) = if i = j then 1 else 0) :
    isometry (procrustes U V) := by
  let W : D → D → ℝ := fun i k => U k i
  have hw : isometry W := iso_rows (T := W) hu
  intro x
  have e : act (procrustes U V) x = act V (act W x) := by
    funext j
    simp only [act, procrustes, W, Finset.mul_sum, Finset.sum_mul, mul_assoc]
    rw [Finset.sum_comm]
  rw [e, iso_rows hv, hw]

theorem certificate [DecidableEq D] {X Y : N → D → ℝ} {U V : D → D → ℝ} {s : D → ℝ}
    (h : factor X Y U V s) (hs : ∀ k, 0 ≤ s k)
    (hu : ∀ i j, dot (U i) (U j) = if i = j then 1 else 0)
    (hut : ∀ i j, dot (fun k => U k i) (fun k => U k j) = if i = j then 1 else 0)
    (hv : ∀ i j, dot (V i) (V j) = if i = j then 1 else 0) :
    isometry (procrustes U V) ∧ score X Y (procrustes U V) = ∑ k, s k ∧
    ∀ T, isometry T → cost X Y (procrustes U V) ≤ cost X Y T := by
  have hq := uv_isometry hut hv
  have hit : ∀ i, act (procrustes U V) (U i) = V i := uv_hit hu
  exact ⟨hq, hit_score h (fun k => by simpa using hv k k) hit, optimal h hs hq hit⟩

def separation (T Q : D → D → ℝ) := ∑ i, err (T i) (Q i)

theorem frame [DecidableEq D] {U : D → D → ℝ}
    (hut : ∀ i j, dot (fun k => U k i) (fun k => U k j) = if i = j then 1 else 0)
    (T Q : D → D → ℝ) :
    (∑ k, err (act T (U k)) (act Q (U k))) = separation T Q := by
  let W : D → D → ℝ := fun i k => U k i
  have hw : isometry W := iso_rows (T := W) hut
  unfold separation err
  rw [Finset.sum_comm]
  conv => rhs; rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  let col : D → ℝ := fun i => T i j - Q i j
  have col_eq (k : D) : act T (U k) j - act Q (U k) j = act W col k := by
    unfold act
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    dsimp [col, W]
    ring
  simp only [col_eq, sq]
  exact hw col

theorem conditioning [DecidableEq D] {X Y : N → D → ℝ} {U V Q T : D → D → ℝ}
    {s : D → ℝ} {m : ℝ} (h : factor X Y U V s) (hs : ∀ k, m ≤ s k)
    (hut : ∀ i j, dot (fun k => U k i) (fun k => U k j) = if i = j then 1 else 0)
    (hq : isometry Q) (ht : isometry T) (hit : ∀ k, act Q (U k) = V k) :
    m * separation T Q ≤ cost X Y T - cost X Y Q := by
  rw [gap h hq ht hit, ← frame hut, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro k _
  rw [hit]
  exact mul_le_mul_of_nonneg_right (hs k) (Finset.sum_nonneg (fun _ _ => sq_nonneg _))

end
end Alignment
#print axioms Alignment.expand
#print axioms Alignment.cost_score
#print axioms Alignment.score_cross
#print axioms Alignment.score_factor
#print axioms Alignment.hit_score
#print axioms Alignment.gap
#print axioms Alignment.optimal
#print axioms Alignment.uv_hit
#print axioms Alignment.upper
#print axioms Alignment.tolerance
#print axioms Alignment.reflection
#print axioms Alignment.iso_rows
#print axioms Alignment.uv_isometry
#print axioms Alignment.certificate
#print axioms Alignment.frame
#print axioms Alignment.conditioning
