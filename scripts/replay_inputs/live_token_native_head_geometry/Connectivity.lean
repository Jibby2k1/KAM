import Mathlib.Data.Real.Basic
import Mathlib.Topology.MetricSpace.Pseudo.Defs

namespace KAM.NativeHeadGeometry

variable {Vertex Space : Type*}

/-- Connectivity by a finite walk at a fixed threshold. -/
inductive Walk (d : Vertex → Vertex → ℝ) (radius : ℝ) : Vertex → Vertex → Prop
  | stay (v : Vertex) : Walk d radius v v
  | step {u v w : Vertex} : d u v ≤ radius → Walk d radius v w → Walk d radius u w

theorem Walk.lift {d e : Vertex → Vertex → ℝ} {r s : ℝ} {u v : Vertex}
    (h : ∀ x y, d x y ≤ r → e x y ≤ s) (path : Walk d r u v) :
    Walk e s u v := by
  induction path with
  | stay v => exact .stay v
  | step edge _ tail => exact .step (h _ _ edge) tail

/-- A contraction, such as a projection of Euclidean coordinates, preserves every
old connection at the same radius if the distance unit is kept fixed. -/
theorem contraction_keeps_connections {d e : Vertex → Vertex → ℝ} {r : ℝ}
    {u v : Vertex} (h : ∀ x y, e x y ≤ d x y) (path : Walk d r u v) :
    Walk e r u v :=
  path.lift (fun x y edge => (h x y).trans edge)

/-- Moving each profile by at most epsilon preserves its old paths at a radius
increased by twice epsilon. The same statement applies in reverse. -/
theorem point_motion_keeps_connections [PseudoMetricSpace Space]
    (old new : Vertex → Space) {ε r : ℝ} {u v : Vertex}
    (bounded : ∀ x, dist (old x) (new x) ≤ ε)
    (path : Walk (fun x y => dist (old x) (old y)) r u v) :
    Walk (fun x y => dist (new x) (new y)) (r + 2 * ε) u v := by
  apply path.lift
  intro x y edge
  have hx : dist (new x) (old x) ≤ ε := by
    rw [dist_comm]
    exact bounded x
  calc
    dist (new x) (new y) ≤ dist (new x) (old x) + dist (old x) (new y) :=
      dist_triangle _ _ _
    _ ≤ dist (new x) (old x) + (dist (old x) (old y) + dist (old y) (new y)) :=
      add_le_add_left (dist_triangle _ _ _) _
    _ ≤ ε + (r + ε) := add_le_add hx (add_le_add edge (bounded y))
    _ = r + 2 * ε := by rw [two_mul, ← add_assoc ε r ε, add_comm ε r, add_assoc]

#print axioms contraction_keeps_connections
#print axioms point_motion_keeps_connections

end KAM.NativeHeadGeometry
