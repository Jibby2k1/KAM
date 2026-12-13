import Spectrum
open SpectralMatch
namespace RelativeSign
noncomputable section
variable {ι : Type} (S : Finset ι) (G : ι → ι → ℝ) (e x y : ι → ℝ)
  (α β a : ℝ)

-- The bilinear kernel of the rank-one matrix vvᵀ.
def kernel (v r s : ι → ℝ) := dot S r v * dot S s v

theorem gram_change (r s : ι → ℝ) :
    kernel S (lin α x β y) r s - kernel S (lin α x (-β) y) r s =
      2*α*β*(dot S r x*dot S s y + dot S r y*dot S s x) := by
  unfold kernel
  simp only [linear_dot]
  ring

theorem average (r s : ι → ℝ) :
    (kernel S (lin α x β y) r s + kernel S (lin α x (-β) y) r s)/2 =
      α^2*kernel S x r s + β^2*kernel S y r s := by
  unfold kernel
  simp only [linear_dot]
  ring

theorem common (b : ℝ) :
    lin a e b (lin (-α) x (-β) y) = lin a e (-b) (lin α x β y) := by
  funext i
  unfold lin
  ring

theorem distinct (hx : dot S x x = 1) (hy : dot S y y = 1)
    (hxy : dot S x y = 0) (ha : 0 < α) (hb : 0 < β) :
    kernel S (lin α x β y) ≠ kernel S (lin α x (-β) y) := by
  intro he
  have h := gram_change S x y α β x y
  rw [he,sub_self,hx,hy,hxy] at h
  have hpos : 0 < α*β := mul_pos ha hb
  linarith

theorem weights (t : ℝ) (hl : 0 < t) (hu : t < 1) :
    0 < Real.sqrt (1-t) ∧ 0 < Real.sqrt t ∧
      (Real.sqrt (1-t))^2 + (Real.sqrt t)^2 = 1 := by
  have pos := sub_pos.mpr hu
  exact ⟨Real.sqrt_pos_of_pos pos,Real.sqrt_pos_of_pos hl,by
    rw [Real.sq_sqrt pos.le,Real.sq_sqrt hl.le]
    ring⟩

theorem units (hx : dot S x x = 1) (hy : dot S y y = 1)
    (hxy : dot S x y = 0) (hw : α^2 + β^2 = 1) :
    dot S (lin α x β y) (lin α x β y) = 1 ∧
    dot S (lin α x (-β) y) (lin α x (-β) y) = 1 :=
  ⟨orthogonal S x y hx hy hxy α β hw,
    orthogonal S x y hx hy hxy α (-β) (by rw [neg_sq,hw])⟩

theorem same (symm : ∀ i ∈ S, ∀ j ∈ S, G i j = G j i)
    (h : B S G x y = 0) (ha : a^2 ≤ 1) :
    pair S G e (lin α x β y) a = pair S G e (lin α x (-β) y) a := by
  rw [cancellation S G e _ symm a ha,cancellation S G e _ symm a ha,
    expand S G x y symm,expand S G x y symm,h]
  ring

-- Values of any linear functional on the two outer controls are m ± w.
def avg (f : ℝ → ℝ) (m w : ℝ) := (f (m+w)+f (m-w))/2

theorem first (m w : ℝ) : avg id m w = m := by
  unfold avg
  simp only [id_eq]
  ring

theorem second (m b X Y : ℝ) :
    avg (fun z => z^2) m (b*(α*X+β*Y)) - avg (fun z => z^2) m (b*(α*X-β*Y)) =
      4*b^2*α*β*X*Y := by
  unfold avg
  ring

theorem control_pair (r : ι → ℝ) (b : ℝ) :
    (dot S r (lin a e b (lin α x β y)) + dot S r (lin a e (-b) (lin α x β y)))/2 =
      a * dot S r e ∧
    ((dot S r (lin a e b (lin α x β y)))^2 + (dot S r (lin a e (-b) (lin α x β y)))^2)/2 =
      avg (fun z => z^2) (a*dot S r e) (b*(α*dot S r x + β*dot S r y)) := by
  unfold avg
  simp only [linear_dot]
  constructor <;> ring

end
end RelativeSign
#print axioms RelativeSign.gram_change
#print axioms RelativeSign.average
#print axioms RelativeSign.common
#print axioms RelativeSign.distinct
#print axioms RelativeSign.weights
#print axioms RelativeSign.units
#print axioms RelativeSign.same
#print axioms RelativeSign.first
#print axioms RelativeSign.second
#print axioms RelativeSign.control_pair
