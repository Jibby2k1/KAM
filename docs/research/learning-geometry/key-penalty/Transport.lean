import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace Transport
noncomputable section

def first (b m g : ℝ) := b*m + (1-b)*g
def second (b v g : ℝ) := b*v + (1-b)*g^2
def step (w lr decay m s eps : ℝ) := (1-lr*decay)*w - lr*m/(s+eps)

theorem first_scale (d b m g : ℝ) :
    first b (m/d) (g/d) = first b m g / d := by
  unfold first
  ring

theorem second_scale (d b v g : ℝ) :
    second b (v/d^2) (g/d) = second b v g / d^2 := by
  unfold second
  ring

theorem scaled_step (d w lr decay m s eps : ℝ) (hd : d ≠ 0) (he : s + eps ≠ 0) :
    step (d*w) (d*lr) (decay/d) (m/d) (s/d) (eps/d) = d * step w lr decay m s eps := by
  unfold step
  rw [← add_div]
  field_simp

end
end Transport
#print axioms Transport.first_scale
#print axioms Transport.second_scale
#print axioms Transport.scaled_step
