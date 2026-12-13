import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

namespace HeadGeom
noncomputable section
structure T where
  a : ℝ
  b : ℝ
  c : ℝ

def mean (x : T) := (x.a+x.b+x.c)/3
def cost (x y : T) := ((x.a-y.a)^2+(x.b-y.b)^2+(x.c-y.c)^2)/3
def cov (x y : T) :=
  ((x.a-mean x)*(y.a-mean y)+(x.b-mean x)*(y.b-mean y)+(x.c-mean x)*(y.c-mean y))/3
def lo (x : T) := x.b-x.a
def hi (x : T) := x.c-x.b
def wide (x : T) := lo x + hi x
def bend (x : T) := lo x - hi x
def rad (x : T) := Real.sqrt (cov x x)
def spread (x y : T) := (rad x-rad y)^2
def shape (x y : T) := 2*(rad x*rad y-cov x y)
def sorted (x : T) := x.a ≤ x.b ∧ x.b ≤ x.c
def det (x y : T) := lo x*hi y-hi x*lo y

theorem plane (x y : T) :
    cov x y = wide x * wide y / 6 + bend x * bend y / 18 := by
  unfold cov mean wide bend lo hi
  ring

theorem isometry (x y : T) :
    cost x y - (mean x-mean y)^2 =
    (wide x-wide y)^2/6 + (bend x-bend y)^2/18 := by
  unfold cost mean wide bend lo hi
  ring

theorem radius (x : T) : rad x ^ 2 = cov x x := by
  unfold rad
  apply Real.sq_sqrt
  rw [plane]
  nlinarith [sq_nonneg (wide x), sq_nonneg (bend x)]

theorem decomposition (x y : T) :
    cost x y = (mean x-mean y)^2 + spread x y + shape x y := by
  have h := isometry x y
  have u := radius x
  have v := radius y
  rw [plane] at u v
  unfold spread shape
  rw [plane]
  linarith

theorem gram (x y : T) :
    (rad x * rad y)^2 = (cov x y)^2 + (det x y)^2 / 27 := by
  rw [mul_pow, radius, radius, plane, plane, plane]
  unfold wide bend det
  ring

theorem components (x y : T) : 0 ≤ spread x y ∧ 0 ≤ shape x y := by
  refine ⟨sq_nonneg _, ?_⟩
  have h : 0 ≤ rad x * rad y := mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have q : cov x y ≤ rad x * rad y := by
    by_contra! hn
    have t := mul_pos (sub_pos.mpr hn) (show 0 < cov x y + rad x * rad y by linarith)
    nlinarith [gram x y, sq_nonneg (det x y)]
  unfold shape
  linarith

theorem cone (x y : T) (hx : sorted x) (hy : sorted y) :
    shape x y ≤ rad x * rad y := by
  have a : 0 ≤ lo x := sub_nonneg.mpr hx.1
  have b : 0 ≤ hi x := sub_nonneg.mpr hx.2
  have c : 0 ≤ lo y := sub_nonneg.mpr hy.1
  have d : 0 ≤ hi y := sub_nonneg.mpr hy.2
  have pair : 0 ≤ 9*cov x y - det x y ∧ 0 ≤ 9*cov x y + det x y := by
    rw [plane]
    unfold wide bend det
    constructor <;> linarith [mul_nonneg a c,mul_nonneg a d,mul_nonneg b c,mul_nonneg b d]
  have pos : 0 ≤ cov x y := by linarith [pair.1,pair.2]
  have q : rad x * rad y ≤ 2 * cov x y := by
    by_contra! hn
    have t := mul_pos (sub_pos.mpr hn) (show 0 < rad x * rad y + 2 * cov x y by linarith)
    nlinarith [gram x y, mul_nonneg pair.1 pair.2]
  unfold shape
  linarith

def reorders (y z : T) : Prop :=
  z = y ∨ z = ⟨y.a,y.c,y.b⟩ ∨ z = ⟨y.b,y.a,y.c⟩ ∨
  z = ⟨y.b,y.c,y.a⟩ ∨ z = ⟨y.c,y.a,y.b⟩ ∨ z = ⟨y.c,y.b,y.a⟩

theorem sorting (x y z : T) (hx : sorted x) (hy : sorted y)
    (p : reorders y z) : cost x y ≤ cost x z := by
  have a := sub_nonneg.mpr hx.1
  have b := sub_nonneg.mpr hx.2
  have c := sub_nonneg.mpr hy.1
  have d := sub_nonneg.mpr hy.2
  rcases p with rfl|rfl|rfl|rfl|rfl|rfl
  · exact le_rfl
  all_goals
    simp only [cost]
    linarith [mul_nonneg a c,mul_nonneg a d,mul_nonneg b c,mul_nonneg b d]

theorem minimum (x y : T) (hx : sorted x) (hy : sorted y) :
    IsLeast {t : ℝ | ∃ z, reorders y z ∧ cost x z = t}
      ((mean x - mean y)^2 + spread x y + shape x y) := by
  rw [← decomposition]
  refine ⟨⟨y,Or.inl rfl,rfl⟩, ?_⟩
  rintro _ ⟨z,h,rfl⟩
  exact sorting x y z hx hy h


theorem zero_iff (x y : T) (hx : sorted x) (hy : sorted y) :
    shape x y = 0 ↔ det x y = 0 := by
  constructor
  · intro h
    unfold shape at h
    have e : rad x * rad y = cov x y := by linarith
    have g := gram x y
    rw [e] at g
    nlinarith
  · intro h
    have g := gram x y
    rw [h] at g
    have s := cone x y hx hy
    have z := (components x y).2
    unfold shape at *
    have a : 0 ≤ rad x * rad y := mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    nlinarith [sq_nonneg (rad x * rad y - cov x y)]

theorem sharp : ∃ x y, sorted x ∧ sorted y ∧
    0 < rad x * rad y ∧ shape x y = rad x * rad y := by
  let x : T := ⟨0,0,1⟩
  let y : T := ⟨0,1,1⟩
  have h : rad x * rad y = 2/9 := by
    have g := gram x y
    have a : 0 ≤ rad x * rad y := mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    have q : (rad x * rad y)^2 = (2/9:ℝ)^2 := by
      rw [g]
      norm_num [x,y,cov,mean,det,lo,hi]
    nlinarith
  refine ⟨x,y,?_,?_,?_,?_⟩
  · norm_num [x,sorted]
  · norm_num [y,sorted]
  · linarith
  · unfold shape
    rw [h]
    norm_num [x,y,cov,mean]

#print axioms sharp
#print axioms zero_iff
#print axioms plane
#print axioms isometry
#print axioms radius
#print axioms decomposition
#print axioms gram
#print axioms components
#print axioms cone
#print axioms sorting
#print axioms minimum
end
end HeadGeom
