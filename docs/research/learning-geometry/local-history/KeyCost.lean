import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace KeyCost
variable {D : Type*} [Fintype D]
abbrev Vec (D : Type*) := D → ℝ

def dot (x y : Vec D) : ℝ := ∑ i, x i * y i
def cost (k : Vec D) : ℝ := dot k k / 2
def affine (a : ℝ) (b k : Vec D) := a + dot b k
def residual (a : ℝ) (b k : Vec D) := cost k - affine a b k
def radial (q k : Vec D) := dot q k - cost k
def intercept (a : ℝ) (b t : Vec D) := a - dot b t - cost t

theorem dot_swap (x y : Vec D) : dot x y = dot y x := by
  simp only [dot, mul_comm]
theorem dot_add (x y z : Vec D) : dot (x + y) z = dot x z + dot y z := by
  simp only [dot, Pi.add_apply, add_mul, Finset.sum_add_distrib]
theorem dot_sub (x y z : Vec D) : dot (x - y) z = dot x z - dot y z := by
  simp only [dot, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]
theorem dot_sum (x y z : Vec D) : dot x (y + z) = dot x y + dot x z := by
  simp only [dot, Pi.add_apply, mul_add, Finset.sum_add_distrib]
theorem split_score (q k b : Vec D) (a : ℝ) :
    radial q k = dot (q - b) k - residual a b k - a := by
  unfold radial residual affine
  rw [dot_sub]
  ring

theorem translate_cost (k t : Vec D) :
    cost (k + t) = cost k + dot t k + cost t := by
  unfold cost
  rw [dot_add, dot_sum, dot_sum, dot_swap k t]
  ring

theorem translate_residual (k t b : Vec D) (a : ℝ) :
    residual (intercept a b t) (b + t) (k + t) = residual a b k := by
  unfold residual affine intercept
  rw [translate_cost, dot_add, dot_sum, dot_sum]
  unfold cost
  ring

theorem translate_score (q k t : Vec D) :
    radial (q + t) (k + t) = radial q k + (dot q t + cost t) := by
  unfold radial
  rw [translate_cost, dot_add, dot_sum, dot_sum]
  unfold cost
  ring

theorem translate_edit (q k t b : Vec D) (a w : ℝ) :
    radial (q + t) (k + t) + w * residual (intercept a b t) (b + t) (k + t) =
    (radial q k + w * residual a b k) + (dot q t + cost t) := by
  rw [translate_score, translate_residual]
  ring

theorem translate_dot_edit (q k t b : Vec D) (a w : ℝ) :
    dot q (k + t) + w * residual (intercept a b t) (b + t) (k + t) =
    (dot q k + w * residual a b k) + dot q t := by
  rw [dot_sum, translate_residual]
  ring

theorem centered_cost (k b : Vec D) (a : ℝ) :
    residual a b k = cost (k - b) - (a + cost b) := by
  unfold residual affine cost
  rw [dot_sub, dot_swap k (k - b), dot_swap b (k - b), dot_sub, dot_sub, dot_swap k b]
  ring

variable {I : Type*}

theorem sphere_iff (K : I → Vec D) (b : Vec D) (q : Vec D) :
    (∃ a : ℝ, ∀ i, radial q (K i) = dot (q - b) (K i) + a) ↔
    (∃ c : ℝ, ∀ i, cost (K i - b) = c) := by
  constructor
  · rintro ⟨a,h⟩
    refine ⟨cost b - a, fun i => ?_⟩
    linarith [h i, split_score q (K i) b 0, centered_cost (K i) b 0]
  · rintro ⟨c,h⟩
    refine ⟨cost b - c, fun i => ?_⟩
    linarith [h i, split_score q (K i) b 0, centered_cost (K i) b 0]

variable [Fintype I]
def prob (s : I → ℝ) (i : I) := Real.exp (s i) / ∑ j, Real.exp (s j)

theorem row_shift (s : I → ℝ) (c : ℝ) (i : I) :
    prob (fun j => s j + c) i = prob s i := by
  simp only [prob, Real.exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_pos c).ne'

def sse (K : I → Vec D) (a : ℝ) (b : Vec D) := ∑ i, (residual a b (K i))^2
def best (K : I → Vec D) (a : ℝ) (b : Vec D) := ∀ x y, sse K a b ≤ sse K x y

theorem translate_sse (K : I → Vec D) (t b : Vec D) (a : ℝ) :
    sse (fun i => K i + t) (intercept a b t) (b + t) = sse K a b := by
  simp only [sse, translate_residual]

theorem translate_best (K : I → Vec D) (t b : Vec D) (a : ℝ) (h : best K a b) :
    best (fun i => K i + t) (intercept a b t) (b + t) := by
  intro x y
  rw [translate_sse]
  let z := y - t
  let u := x + dot z t + cost t
  have e : intercept u z t = x := by unfold intercept u; ring
  have g : z + t = y := sub_add_cancel y t
  have f := translate_sse K t z u
  rw [e,g] at f
  rw [f]
  exact h u z


def mid (b y : Vec D) : Vec D := fun i => (b i + y i) / 2

theorem mid_dot (b y k : Vec D) :
    dot (mid b y) k = (dot b k + dot y k) / 2 := by
  simp only [dot, mid, ← Finset.sum_add_distrib]
  rw [div_eq_mul_inv, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem mid_residual (b y k : Vec D) (a x : ℝ) :
    residual ((a+x)/2) (mid b y) k = (residual a b k + residual x y k) / 2 := by
  unfold residual affine
  rw [mid_dot]
  ring

theorem mid_identity (K : I → Vec D) (a : ℝ) (b : Vec D) (x : ℝ) (y : Vec D) :
    ∑ i, (residual a b (K i) - residual x y (K i))^2 =
    2 * sse K a b + 2 * sse K x y - 4 * sse K ((a+x)/2) (mid b y) := by
  simp only [sse, mid_residual, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem equal_on_fit (K : I → Vec D) {a x : ℝ} {b y : Vec D}
    (h : best K a b) (g : best K x y) :
    ∀ i, residual a b (K i) = residual x y (K i) := by
  have hz : ∑ i, (residual a b (K i) - residual x y (K i))^2 = 0 := by
    apply le_antisymm
    · rw [mid_identity]
      linarith [h ((a+x)/2) (mid b y), g ((a+x)/2) (mid b y)]
    · exact Finset.sum_nonneg fun _ _ => sq_nonneg _
  intro i
  have he := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg
    (residual a b (K j) - residual x y (K j)))).mp hz i (Finset.mem_univ i)
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp he)

/-- The augmented design is injective on coefficient pairs. -/
def fullRank (K : I → Vec D) : Prop :=
  ∀ (a x : ℝ) (b y : Vec D), (∀ i, affine a b (K i) = affine x y (K i)) →
    a = x ∧ b = y

theorem fit_unique (K : I → Vec D) {a x : ℝ} {b y : Vec D}
    (h : best K a b) (g : best K x y) (hr : fullRank K) :
    a = x ∧ b = y := by
  apply hr
  intro i
  have he := equal_on_fit K h g i
  unfold residual at he
  linarith

omit [Fintype I] in
theorem translate_fullRank (K : I → Vec D) (t : Vec D) (hr : fullRank K) :
    fullRank (fun i => K i + t) := by
  intro a x b y h
  have hs : ∀ i, affine (a + dot b t) b (K i) = affine (x + dot y t) y (K i) := by
    intro i
    have he := h i
    simp only [affine, dot_sum] at he ⊢
    linarith
  obtain ⟨ha,hb⟩ := hr _ _ _ _ hs
  rw [hb] at ha
  exact ⟨add_right_cancel ha,hb⟩

theorem refit (K : I → Vec D) (t : Vec D) {a x : ℝ} {b y : Vec D}
    (h : best K a b) (g : best (fun i => K i + t) x y)
    (hr : fullRank K) (k : Vec D) :
    residual x y (k + t) = residual a b k := by
  obtain ⟨ha,hb⟩ := fit_unique _ g (translate_best K t b a h) (translate_fullRank K t hr)
  rw [ha,hb,translate_residual]
end KeyCost
#print axioms KeyCost.dot_swap
#print axioms KeyCost.dot_add
#print axioms KeyCost.dot_sub
#print axioms KeyCost.dot_sum
#print axioms KeyCost.split_score
#print axioms KeyCost.translate_cost
#print axioms KeyCost.translate_residual
#print axioms KeyCost.translate_score
#print axioms KeyCost.translate_edit
#print axioms KeyCost.translate_dot_edit
#print axioms KeyCost.centered_cost
#print axioms KeyCost.sphere_iff
#print axioms KeyCost.row_shift
#print axioms KeyCost.translate_sse
#print axioms KeyCost.translate_best
#print axioms KeyCost.mid_dot
#print axioms KeyCost.mid_residual
#print axioms KeyCost.mid_identity
#print axioms KeyCost.equal_on_fit
#print axioms KeyCost.fit_unique
#print axioms KeyCost.translate_fullRank
#print axioms KeyCost.refit
