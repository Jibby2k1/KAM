import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Compare two rays from a common post-decay state. Positive saves loss. -/
namespace Length
noncomputable section
variable (u a v b t x y : ℝ)

/-- Negative directional derivative g, second directional derivative k. -/
def gain (g k r : ℝ) : ℝ := g*r - k*r^2/2

/-- Loss under the first direction at x minus loss under the second at y. -/
def saving (u a v b x y : ℝ) := gain v b y - gain u a x

/-- Loss penalty for leaving length t in favor of r on one ray. -/
def penalty (g k t r : ℝ) := (r-t)*(k*(r+t)/2-g)

theorem matched (ht : 0 < t) :
    0 < saving u a v b t t ↔ t*(b-a)/2 < v-u := by
  rw [show saving u a v b t t = t*((v-u)-t*(b-a)/2) by unfold saving gain; ring]
  rw [mul_pos_iff_of_pos_left ht, sub_pos]

theorem crossing :
    saving u a v b x y =
      saving u a v b t t - (penalty v b t y - penalty u a t x) := by
  unfold saving gain penalty
  ring

theorem reversal (ht : 0 < t) :
    (0 < saving u a v b t t ∧ saving u a v b x y < 0) ↔
    (t*(b-a)/2 < v-u ∧ saving u a v b t t < penalty v b t y - penalty u a t x) := by
  rw [matched u a v b t ht, crossing u a v b t x y, sub_neg]

theorem recovery (ht : 0 < t) :
    (saving u a v b t t < 0 ∧ 0 < saving u a v b x y) ↔
    (v-u < t*(b-a)/2 ∧ penalty v b t y - penalty u a t x < saving u a v b t t) := by
  have h : saving u a v b t t < 0 ↔ v-u < t*(b-a)/2 := by
    rw [show saving u a v b t t = t*((v-u)-t*(b-a)/2) by unfold saving gain; ring]
    have eq : -(t*((v-u)-t*(b-a)/2)) = t*(t*(b-a)/2-(v-u)) := by ring
    rw [← neg_pos, eq, mul_pos_iff_of_pos_left ht, sub_pos]
  rw [h, crossing u a v b t x y, sub_pos]

/-- No division by curvature. The right side can be nonpositive. -/
theorem square :
    2*b*saving u a v b x y = (v^2-2*b*gain u a x) - (b*y-v)^2 := by
  unfold saving gain
  ring

theorem interval (hb : 0 < b) :
    0 < saving u a v b x y ↔ (b*y-v)^2 < v^2-2*b*gain u a x := by
  have h : 0 < 2*b := by linarith
  rw [← mul_pos_iff_of_pos_left h, square, sub_pos]

theorem optimal (hb : 0 < b) :
    saving u a v b x (v/b) - saving u a v b x y = b/2*(y-v/b)^2 := by
  unfold saving gain
  field_simp
  ring

/-- Explicit errors, including any rounding, bounded on each evaluated point. -/
theorem robust (e f A B : ℝ)
    (hA : |A-gain u a x| ≤ e) (hB : |B-gain v b y| ≤ f) :
    |(B-A)-saving u a v b x y| ≤ e+f := by
  rw [abs_le] at hA hB ⊢
  unfold saving
  constructor <;> linarith

theorem robustFlip (e m n : ℝ)
    (hm : |m-saving u a v b t t| ≤ e) (hn : |n-saving u a v b x y| ≤ e)
    (h : e < saving u a v b t t)
    (h' : saving u a v b t t + e < penalty v b t y - penalty u a t x) :
    0 < m ∧ n < 0 := by
  rw [abs_le] at hm hn
  have eq := crossing u a v b t x y
  constructor <;> linarith

theorem witness :
    saving (7/4) 1 2 1 2 2 = 1/2 ∧
    saving (7/4) 1 2 1 2 1 = 0 ∧
    saving (7/4) 1 2 1 2 3 = 0 ∧
    saving (7/4) 1 2 1 2 4 = -(3/2) := by
  unfold saving gain
  constructor
  · ring
  constructor
  · ring
  constructor <;> ring

/-- Equal matched and free savings. Opposite slope rankings. -/
theorem ambiguity :
    2 < (9/4 : ℝ) ∧
    saving (9/4) 1 2 1 1 1 = -(1/4) ∧
    saving (9/4) 1 2 1 1 2 = 1/4 ∧
    (15/8 : ℝ) < 2 ∧
    saving (15/8) (1/4) 2 1 1 1 = -(1/4) ∧
    saving (15/8) (1/4) 2 1 1 2 = 1/4 := by
  unfold saving gain
  constructor
  · linarith
  constructor
  · ring
  constructor
  · ring
  constructor
  · linarith
  constructor <;> ring

/-- Identical second displacement in both arms can reverse the first-step ranking.
    Loss is (z-2)^2 / 2. States at step one are z=1 and z=2. -/
theorem continuation :
    ((1:ℝ)-2)^2/2 - (2-2)^2/2 = 1/2 ∧
    ((1:ℝ)+1-2)^2/2 - (2+1-2)^2/2 = -(1/2) := by
  constructor <;> ring

end
end Length
#print axioms Length.matched
#print axioms Length.crossing
#print axioms Length.reversal
#print axioms Length.square
#print axioms Length.interval
#print axioms Length.optimal
#print axioms Length.robust
#print axioms Length.robustFlip
#print axioms Length.witness
#print axioms Length.continuation
#print axioms Length.recovery
#print axioms Length.ambiguity
