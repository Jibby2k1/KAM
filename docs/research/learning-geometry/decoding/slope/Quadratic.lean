import Distance

noncomputable section
namespace Broad
open Finset
variable {X F : Type} [Fintype X] [Fintype F]

def mixed (v : X → ℝ) (φ : X → F → ℝ) (f g : F) := ∑ x, v x * (φ x f * φ x g)

def curvature (v : X → ℝ) (φ : X → F → ℝ) :=
  2 * (∑ f, mixed v φ f f) ^ 2 + 4 * ∑ f, ∑ g, mixed v φ f g ^ 2

theorem two_coordinates (v a b : X → ℝ)
    (hz : mass v = 0) (ha : ∑ x, v x * a x = 0) (hb : ∑ x, v x * b x = 0) :
    pair v (fun x y => (a x - a y) ^ 2 * (b x - b y) ^ 2) =
      2 * (∑ x, v x * (a x * a x)) * (∑ x, v x * (b x * b x)) +
        4 * (∑ x, v x * (a x * b x)) ^ 2 := by
  let aa := fun x => a x * a x
  let bb := fun x => b x * b x
  let ab := fun x => a x * b x
  let all := fun x => aa x * bb x
  let aab := fun x => aa x * b x
  let abb := fun x => a x * bb x
  calc
    _ = pair v (fun x _ => all x * 1) + pair v (fun _ y => 1 * all y) +
        pair v (fun x y => aa x * bb y) + pair v (fun x y => bb x * aa y) +
        4 * pair v (fun x y => ab x * ab y) -
        2 * (pair v (fun x y => aab x * b y) + pair v (fun x y => b x * aab y) +
        pair v (fun x y => abb x * a y) + pair v (fun x y => a x * abb y)) := by
      simp only [pair, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
      apply sum_congr rfl
      intro x _
      apply sum_congr rfl
      intro y _
      simp only [all, aa, bb, ab, aab, abb]
      ring
    _ = _ := by
      rw [factor v all (fun _ => 1), factor v (fun _ => 1) all, factor v aa bb,
        factor v bb aa, factor v ab ab, factor v aab b, factor v b aab,
        factor v abb a, factor v a abb]
      unfold mass at hz
      simp only [mul_one, hz, ha, hb, zero_mul, mul_zero, aa, bb, ab]
      ring

theorem pair_sum (v : X → ℝ) (h : F → X → X → ℝ) :
    pair v (fun x y => ∑ f, h f x y) = ∑ f, pair v (h f) := by
  simp only [pair, mul_sum]
  rw [sum_comm (s := (univ : Finset F)) (t := (univ : Finset X))]
  apply sum_congr rfl
  intro x _
  rw [sum_comm (s := (univ : Finset F)) (t := (univ : Finset X))]

theorem distance_square (v : X → ℝ) (φ : X → F → ℝ)
    (hz : mass v = 0) (hm : ∀ f, moment v φ f = 0) :
    pair v (fun x y => distance φ x y ^ 2) = curvature v φ := by
  calc
    _ = ∑ f, ∑ g, pair v (fun x y =>
        (φ x f - φ y f) ^ 2 * (φ x g - φ y g) ^ 2) := by
      have he : (fun x y => distance φ x y ^ 2) = (fun x y =>
          ∑ f, ∑ g, (φ x f - φ y f) ^ 2 * (φ x g - φ y g) ^ 2) := by
        funext x y
        rw [distance, sq, sum_mul]
        simp only [mul_sum]
      rw [he, pair_sum v (fun f x y => ∑ g,
          (φ x f - φ y f) ^ 2 * (φ x g - φ y g) ^ 2)]
      apply sum_congr rfl
      intro f _
      exact pair_sum v (fun g x y => (φ x f - φ y f) ^ 2 * (φ x g - φ y g) ^ 2)
    _ = ∑ f, ∑ g, (2 * mixed v φ f f * mixed v φ g g + 4 * mixed v φ f g ^ 2) := by
      apply sum_congr rfl
      intro f _
      apply sum_congr rfl
      intro g _
      exact two_coordinates v (fun x => φ x f) (fun x => φ x g) hz (hm f) (hm g)
    _ = _ := by
      simp only [curvature, sum_add_distrib, ← mul_sum, ← sum_mul, sq, mul_assoc]

#print axioms two_coordinates
#print axioms pair_sum
#print axioms distance_square

end Broad
