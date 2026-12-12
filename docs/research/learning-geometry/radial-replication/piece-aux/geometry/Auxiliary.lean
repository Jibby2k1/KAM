import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
open Finset
namespace Aux
noncomputable section
variable {ι : Type} (S : Finset ι) (w g a : ι → ℝ)

def dot (u v : ι → ℝ) : ℝ := ∑ i ∈ S, w i * u i * v i
def blend (s : ℝ) (i : ι) := g i + s*a i
def scale (s : ℝ) (i : ι) := s * g i
def move (u : ι → ℝ) (i : ι) := -(w i * u i)

theorem linear_loss (u : ι → ℝ) :
    ∑ i ∈ S, g i * move w u i = - dot S w g u := by
  unfold move dot
  rw [← sum_neg_distrib]
  exact sum_congr rfl fun _ _ => by ring

theorem length (u : ι → ℝ) (hw : ∀ i ∈ S, 0 < w i) :
    ∑ i ∈ S, (move w u i)^2 / w i = dot S w u u := by
  unfold move dot
  refine sum_congr rfl fun i hi => ?_
  have h := hw i hi
  field_simp

theorem scaled (s : ℝ) :
    dot S w g (scale a s) = s*dot S w g a ∧
    dot S w (scale a s) (scale a s) = s^2*dot S w a a := by
  unfold dot scale
  rw [mul_sum, mul_sum]
  constructor <;> exact sum_congr rfl fun _ _ => by ring

theorem expand (s : ℝ) :
    dot S w g (blend g a s) = dot S w g g + s*dot S w g a ∧
    dot S w (blend g a s) (blend g a s) =
      dot S w g g + (2*s)*dot S w g a + s^2*dot S w a a := by
  unfold dot blend
  simp only [mul_sum, ← sum_add_distrib]
  constructor <;> exact sum_congr rfl fun _ _ => by ring

theorem nonneg (hw : ∀ i ∈ S, 0 < w i) : 0 ≤ dot S w g g := by
  refine sum_nonneg fun i hi => ?_
  rw [mul_assoc]
  exact mul_nonneg (hw i hi).le (mul_self_nonneg _)

variable {G A : ℝ} (hG : 0 < G) (hA : 0 < A)
  (g2 : dot S w g g = G^2) (a2 : dot S w a a = A^2)

def cosine (G A : ℝ) := dot S w g a / (G*A)
def size (l c : ℝ) := 1 + 2*l*c + l^2
def keep (l c : ℝ) := (1+l*c) / Real.sqrt (size l c)

include hG hA g2 a2
theorem formulas (l : ℝ) :
    let c := cosine S w g a G A
    let u := blend g a (l*G/A)
    dot S w g u = G^2*(1+l*c) ∧ dot S w u u = G^2*size l c ∧
    dot S w (scale a (l*G/A)) (scale a (l*G/A)) = (l*G)^2 := by
  dsimp only
  rw [(expand S w g a _).1,(expand S w g a _).2,(scaled S w g a _).2,g2,a2]
  unfold cosine size
  refine ⟨?_,?_,?_⟩ <;> field_simp

theorem cosine_bounds (hw : ∀ i ∈ S, 0 < w i) :
    -1 ≤ cosine S w g a G A ∧ cosine S w g a G A ≤ 1 := by
  have aux (l : ℝ) : 0 ≤ size l (cosine S w g a G A) := by
    apply nonneg_of_mul_nonneg_right _ (sq_pos_of_pos hG)
    rw [← (formulas S w g a hG hA g2 a2 l).2.1]
    exact nonneg S w _ hw
  have b := aux 1
  have d := aux (-1)
  unfold size at b d
  constructor <;> linarith

omit hG hA g2 a2
theorem angle {l c : ℝ} (hl : 0 ≤ l) (lt : l < 1) (bc : -1 ≤ c) (tc : c ≤ 1) :
    0 < 1+l*c ∧ 0 < size l c ∧
    Real.sqrt (1-l^2) ≤ keep l c ∧ keep l c ≤ 1 ∧
    (keep l c = 1 ↔ l = 0 ∨ c^2 = 1) := by
  have h : 0 < 1+l*c := by nlinarith
  have hn : 0 < size l c := by unfold size; nlinarith [sq_pos_of_pos (sub_pos.mpr lt)]
  have r := Real.sqrt_pos_of_pos hn
  have sr := Real.sq_sqrt hn.le
  have eq : size l c - (1+l*c)^2 = l^2*(1-c^2) := by unfold size; ring
  have h0 : 0 ≤ l^2*(1-c^2) := mul_nonneg (sq_nonneg _) (by nlinarith)
  refine ⟨h,hn,?_,?_,?_⟩
  · rw [Real.sqrt_le_iff]
    unfold keep
    refine ⟨(div_pos h r).le,?_⟩
    rw [div_pow,sr,le_div_iff₀ hn]
    have id : (1+l*c)^2-(1-l^2)*size l c = l^2*(l+c)^2 := by unfold size; ring
    linarith [mul_nonneg (sq_nonneg l) (sq_nonneg (l+c))]
  · unfold keep
    rw [div_le_iff₀ r,one_mul]
    nlinarith
  · unfold keep
    rw [div_eq_iff r.ne',one_mul]
    constructor
    · intro e
      have hzero : l^2*(1-c^2)=0 := by rw [← eq,e,sr]; ring
      rcases mul_eq_zero.mp hzero with k|k
      · exact Or.inl (by nlinarith)
      · exact Or.inr (by linarith)
    · intro e
      have hzero : l^2*(1-c^2)=0 := by rcases e with e|e <;> simp [e]
      nlinarith

theorem tight {l : ℝ} (hl : 0 ≤ l) (lt : l < 1) :
    keep l (-l) = Real.sqrt (1-l^2) := by
  have hp : 0 < 1-l^2 := by nlinarith
  unfold keep
  rw [show size l (-l) = 1-l^2 by unfold size; ring,
    div_eq_iff (Real.sqrt_pos_of_pos hp).ne',← sq,Real.sq_sqrt hp.le]
  ring

include hG hA g2 a2
theorem unscaled {l : ℝ} (hl : 0 < l) :
    let c := cosine S w g a G A
    let u := blend g a (l*G/A)
    (-dot S w g u < -dot S w g g ↔ 0 < c) ∧
    (-dot S w g u < 0 ↔ 0 < 1+l*c) := by
  dsimp only
  rw [(formulas S w g a hG hA g2 a2 l).1,g2]
  have gp := sq_pos_of_pos hG
  constructor
  · rw [neg_lt_neg_iff]
    have hmul : 0 < G^2*l*cosine S w g a G A ↔ 0 < cosine S w g a G A :=
      mul_pos_iff_of_pos_left (mul_pos gp hl)
    rw [← hmul]
    constructor <;> intro h <;> linarith
  · rw [neg_lt_zero,mul_pos_iff_of_pos_left gp]

theorem descent {l : ℝ} (hw : ∀ i ∈ S, 0 < w i) (hl : 0 ≤ l) (lt : l < 1) :
    let c := cosine S w g a G A
    let u := blend g a (l*G/A)
    let v := scale u (1/Real.sqrt (size l c));
    -dot S w g u < 0 ∧ dot S w v v = dot S w g g ∧
    -dot S w g v = -(G^2*keep l c) ∧
    -dot S w g g ≤ -dot S w g v ∧ -dot S w g v < 0 := by
  let c := cosine S w g a G A
  let u := blend g a (l*G/A)
  let v := scale u (1/Real.sqrt (size l c))
  obtain ⟨hc,ht⟩ := cosine_bounds S w g a hG hA g2 a2 hw
  obtain ⟨hp,hs,_,hk,_⟩ := angle hl lt hc ht
  have hg := sq_pos_of_pos hG
  obtain ⟨hu,huu,_⟩ := formulas S w g a hG hA g2 a2 l
  have hv : dot S w g v = G^2*keep l c := by
    unfold v
    rw [(scaled S w g u _).1]
    unfold u
    rw [hu]
    unfold keep
    ring
  refine ⟨neg_lt_zero.mpr (hu.symm ▸ mul_pos hg hp), ?_, congrArg Neg.neg hv, ?_, ?_⟩
  · change dot S w v v = dot S w g g
    unfold v
    rw [(scaled S w g u _).2,div_pow,Real.sq_sqrt hs.le]
    unfold u
    rw [huu,g2]
    change 0 < size l c at hs
    change 1^2 / size l c * (G^2 * size l c) = G^2
    field_simp
  · change -dot S w g g ≤ -dot S w g v
    rw [hv,g2,neg_le_neg_iff]
    exact mul_le_of_le_one_right hg.le hk
  · change -dot S w g v < 0
    rw [hv,neg_lt_zero]
    exact mul_pos hg (div_pos hp (Real.sqrt_pos_of_pos hs))

omit hG hA g2 a2
theorem reversal :
    let x : Fin 2 → ℝ := fun _ => 1
    let y : Fin 2 → ℝ := fun i => if i = 0 then 2 else -1
    let d : Fin 2 → ℝ := fun i => if i = 0 then 1 else 4
    (∀ i, 0 < d i) ∧ dot univ x x y = 1 ∧ dot univ d x y = -2 := by
  dsimp only
  constructor
  · intro i
    split <;> norm_num
  · norm_num [dot,Fin.sum_univ_two]
-- No optimizer assumptions for this comparison of realized parameter moves.
theorem actual_change (u v : ι → ℝ) :
    (∑ i ∈ S, g i * v i) - (∑ i ∈ S, g i * u i) =
      ∑ i ∈ S, g i * (v i - u i) := by
  simp only [mul_sub,sum_sub_distrib]

theorem zero_native (u : ι → ℝ) (h : ∀ i ∈ S, g i = 0) :
    ∑ i ∈ S, g i * u i = 0 := by
  exact sum_eq_zero fun i hi => by rw [h i hi,zero_mul]

theorem zero_auxiliary (h : ∀ i ∈ S, a i = 0) (s : ℝ) (i : ι) (hi : i ∈ S) :
    blend g a s i = g i := by simp [blend,h i hi]

-- Even a smaller auxiliary term can yield ascent if the ratio
-- is fixed before reweighting rather than in the metric of the step.
theorem ascent :
    let x : Fin 2 → ℝ := fun _ => 1
    let y : Fin 2 → ℝ := fun i => if i = 0 then 1/2 else -6/5
    let d : Fin 2 → ℝ := fun i => if i = 0 then 1 else 10
    let b := scale y 1
    dot univ x b b < dot univ x x x ∧ dot univ d x (blend x b 1) = -1/2 := by
  norm_num [dot,scale,blend,Fin.sum_univ_two]
end
end Aux
#print axioms Aux.linear_loss
#print axioms Aux.length
#print axioms Aux.scaled
#print axioms Aux.expand
#print axioms Aux.nonneg
#print axioms Aux.formulas
#print axioms Aux.cosine_bounds
#print axioms Aux.angle
#print axioms Aux.tight
#print axioms Aux.unscaled
#print axioms Aux.descent
#print axioms Aux.reversal
#print axioms Aux.actual_change
#print axioms Aux.zero_native
#print axioms Aux.zero_auxiliary
#print axioms Aux.ascent
