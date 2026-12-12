import Mathlib.Topology.Algebra.Ring.Real
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Topology.Algebra.Order.Field
import Mathlib.Topology.Algebra.Order.Archimedean
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
open Filter Topology Finset
namespace Reader
noncomputable section
abbrev Surface := ℝ → ℝ → ℝ → ℝ
def swaps (f : Surface) : ℝ :=
  let m := fun y z => f 1 y z - f 0 y z
  (m 0 0 + m 0 0 + m 1 0 + m 0 1 + m 1 1 + m 1 1) / 6

def left (g : ℝ → ℝ) (n : ℕ) :=
  (1 / (n : ℝ)) * ∑ i ∈ range n, g ((i : ℝ) * (1 / (n : ℝ)))

def integrated (f : Surface) (v : ℝ) : Prop :=
  ∃ g : ℝ → ℝ, (∀ t : ℝ, Tendsto (fun h => (f (t+h) t t - f t t t)/h)
    (𝓝[≠] 0) (𝓝 (g t))) ∧ Tendsto (left g) atTop (𝓝 v)

theorem unique {f : Surface} {v w : ℝ} (hv : integrated f v) (hw : integrated f w) : v = w := by
  obtain ⟨g, hg, gv⟩ := hv
  obtain ⟨k, hk, kw⟩ := hw
  have : g = k := funext fun t => tendsto_nhds_unique (hg t) (hk t)
  rw [this] at gv
  exact tendsto_nhds_unique gv kw

def quad (a b c t : ℝ) := a + b*t + c*t^2

theorem sum_quad (a b c h : ℝ) (n : ℕ) :
    ∑ i ∈ range n, quad a b c ((i:ℝ)*h) =
    n*a + b*h*n*(n-1:ℝ)/2 + c*h^2*n*(n-1:ℝ)*(2*n-1:ℝ)/6 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ih]
    push_cast
    unfold quad
    ring

theorem integral_quad (a b c : ℝ) :
    Tendsto (left (quad a b c)) atTop (𝓝 (a + b/2 + c/3)) := by
  have h := tendsto_one_div_atTop_nhds_zero_nat
  have u := (tendsto_const_nhds (x := (1:ℝ))).sub h
  have v := (tendsto_const_nhds (x := (2:ℝ))).sub h
  have q := (tendsto_const_nhds (x := a)).add
    (((tendsto_const_nhds (x := b/2)).mul u).add
      (((tendsto_const_nhds (x := c/6)).mul u).mul v))
  rw [show a + b/2 + c/3 = a + (b/2*(1-0) + c/6*(1-0)*(2-0)) by ring]
  apply q.congr'
  filter_upwards [eventually_gt_atTop 0] with n hn
  have : (n:ℝ) ≠ 0 := by positivity
  unfold left
  rw [sum_quad]
  field_simp
  ring

variable (B : ℝ → ℝ → ℝ) (a b c d k : ℝ)
def family (x y z : ℝ) : ℝ :=
  B y z + x*(a + b*y + c*z + d*y*z) + 6*k*(x-y)*x*(1-x)

theorem value : swaps (family B a b c d k) = a + (b+c)/2 + d/3 := by
  unfold swaps family
  dsimp
  ring

theorem integral_family :
    integrated (family B a b c d k) (swaps (family B a b c d k) + k) := by
  refine ⟨quad a (b+c+6*k) (d-6*k), ?_, ?_⟩
  · intro t
    have h : Tendsto (fun h : ℝ => h) (𝓝[≠] 0) (𝓝 0) :=
      tendsto_id.mono_left nhdsWithin_le_nhds
    have u := (tendsto_const_nhds (x := t)).add h
    have v := (tendsto_const_nhds (x := (1:ℝ))).sub u
    have q := (tendsto_const_nhds (x := a+b*t+c*t+d*t*t)).add
      (((tendsto_const_nhds (x := 6*k)).mul u).mul v)
    rw [show quad a (b+c+6*k) (d-6*k) t =
      a+b*t+c*t+d*t*t+6*k*(t+0)*(1-(t+0)) by unfold quad; ring]
    apply q.congr'
    filter_upwards [self_mem_nhdsWithin] with h hn
    have : h ≠ 0 := hn
    unfold family
    field_simp
    ring
  · rw [value, show a + (b+c)/2 + d/3 + k =
      a + (b+c+6*k)/2 + (d-6*k)/3 by ring]
    exact integral_quad _ _ _

theorem agreement_iff : integrated (family B a b c d k) (swaps (family B a b c d k)) ↔ k = 0 := by
  constructor
  · intro h
    have := unique h (integral_family B a b c d k)
    linarith
  · rintro rfl
    simpa using integral_family B a b c d 0

theorem hidden (x y z : ℝ) (h : x = 0 ∨ x = 1 ∨ x = y) :
    family B a b c d k x y z = family B a b c d 0 x y z := by
  rcases h with rfl | rfl | rfl <;> simp [family]

theorem multiaffine :
    integrated (family B a b c d 0) (swaps (family B a b c d 0)) :=
  (agreement_iff B a b c d 0).mpr rfl

theorem counterexample : ∃ f : Surface,
    (∀ x y z, x = 0 ∨ x = 1 ∨ x = y → f x y z = x) ∧
    swaps f = 1 ∧ integrated f 2 ∧ ¬integrated f (swaps f) := by
  let Z := fun _ _ : ℝ => (0:ℝ)
  refine ⟨family Z 1 0 0 0 1, ?_, ?_, ?_, ?_⟩
  · intro x y z h
    rw [hidden Z 1 0 0 0 1 x y z h]
    simp [family, Z]
  · rw [value]
    ring
  · have h := integral_family Z 1 0 0 0 1
    rw [value] at h
    norm_num at h
    exact h
  · rw [agreement_iff]
    norm_num

theorem simpson_quad (a b c u v : ℝ) :
    (v-u) * (quad a b c u + 4 * quad a b c ((u+v)/2) + quad a b c v) / 6 =
      (a*v + b*v^2/2 + c*v^3/3) - (a*u + b*u^2/2 + c*u^3/3) := by
  unfold quad
  ring

#print axioms multiaffine
#print axioms counterexample
#print axioms simpson_quad
#print axioms unique
#print axioms sum_quad
#print axioms integral_quad
#print axioms value
#print axioms integral_family
#print axioms agreement_iff
#print axioms hidden
end
end Reader
