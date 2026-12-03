import ChordGroupDecomposition

namespace KAM.NestedMenuDecomposition

open KAM.ChordGroupDecomposition

noncomputable section

inductive Dose where | low | mid | high
  deriving DecidableEq

open Dose
abbrev Grid := Dose → Dose → ℝ
abbrev Cube := Dose → Dose → Dose → ℝ

def edgeMean (r : Dose → ℝ) : ℝ := diagonal (r low) (r high)
def pool (r : Dose → ℝ) : ℝ := (edgeMean r + r mid) / 2

def cellsEE (g : Grid) : ℝ := productCorners (g low low) (g low high) (g high low) (g high high)
def cellsCE (g : Grid) : ℝ := edgeMean (g mid)
def cellsEC (g : Grid) : ℝ := edgeMean (fun x => g x mid)
def cellsCC (g : Grid) : ℝ := g mid mid

def diagGap (g : Grid) : ℝ := diagonal (g low low) (g high high) - cellsCC g
def coupling (g : Grid) : ℝ := interaction (g low low) (g low high) (g high low) (g high high) / 4
def marginalX (g : Grid) : ℝ := centeringA (cellsEE g) (cellsCE g) (cellsEC g) (cellsCC g)
def marginalY (g : Grid) : ℝ := centeringB (cellsEE g) (cellsCE g) (cellsEC g) (cellsCC g)

def collapsed (f : Cube) : Grid := fun a c => f a a c
def slice (f : Cube) (c : Dose) : Grid := fun x y => f x y c
def pooledSlice (f : Cube) : Grid := fun x y => pool (f x y)

def pooledCoupling (f : Cube) : ℝ := pool (fun c => coupling (slice f c))
def pooledCenterX (f : Cube) : ℝ := pool (fun c => marginalX (slice f c))
def pooledCenterY (f : Cube) : ℝ := pool (fun c => marginalY (slice f c))

theorem slice_identity (g : Grid) :
    diagGap g = coupling g + marginalX g + marginalY g := by
  simpa only [diagGap, coupling, marginalX, marginalY, cellsEE, sub_self, add_zero] using
    exact_diagonal_decomposition (g low low) (g low high) (g high low) (g high high)
      (cellsCE g) (cellsEC g) (cellsCC g) (cellsCC g)

/-- The inherited outer group A is the pooled diagonal-minus-center gap of the two-row slices. -/
theorem group_A_is_pooled_diagonal_gap (f : Cube) :
    marginalX (collapsed f) = pool (fun c => diagGap (slice f c)) := by
  unfold marginalX centeringA collapsed pool diagGap slice cellsEE cellsCE cellsEC cellsCC
    edgeMean productCorners diagonal
  ring

theorem pooled_components_are_components_of_pooled_slice (f : Cube) :
    pooledCoupling f = coupling (pooledSlice f) ∧
    pooledCenterX f = marginalX (pooledSlice f) ∧
    pooledCenterY f = marginalY (pooledSlice f) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold pooledCoupling coupling pooledSlice slice pool edgeMean interaction diagonal
    ring
  · unfold pooledCenterX marginalX pooledSlice slice pool centeringA
      cellsEE cellsCE cellsEC cellsCC edgeMean productCorners diagonal
    ring
  · unfold pooledCenterY marginalY pooledSlice slice pool centeringB
      cellsEE cellsCE cellsEC cellsCC edgeMean productCorners diagonal
    ring

theorem nested_group_A (f : Cube) :
    marginalX (collapsed f) = pooledCoupling f + pooledCenterX f + pooledCenterY f := by
  rw [group_A_is_pooled_diagonal_gap]
  simp only [pooledCoupling, pooledCenterX, pooledCenterY, pool, edgeMean, diagonal, slice_identity]
  ring

theorem complete_nested_identity (f : Cube) :
    diagGap (collapsed f) = coupling (collapsed f) +
      pooledCoupling f + pooledCenterX f + pooledCenterY f + marginalY (collapsed f) := by
  rw [slice_identity (collapsed f), nested_group_A]
  ring

def evenModeration (r : Dose → ℝ) : ℝ := (edgeMean r - r mid) / 2
def oddModeration (r : Dose → ℝ) : ℝ := (r high - r low) / 2

/-- Pool, symmetric moderation and endpoint tilt reconstruct all three responses. -/
theorem moderation_reconstructs_levels (r : Dose → ℝ) :
    r low = pool r + evenModeration r - oddModeration r ∧
    r mid = pool r - evenModeration r ∧
    r high = pool r + evenModeration r + oddModeration r := by
  refine ⟨?_, ?_, ?_⟩
  · unfold pool evenModeration oddModeration edgeMean diagonal
    ring
  · unfold pool evenModeration edgeMean diagonal
    ring
  · unfold pool evenModeration oddModeration edgeMean diagonal
    ring

theorem pooled_minus_center_is_even_moderation (r : Dose → ℝ) :
    pool r - r mid = evenModeration r := by
  unfold pool evenModeration
  ring

def signedEndpoint : Dose → ℝ
  | low => -1
  | mid => 0
  | high => 1
def endpointIndicator : Dose → ℝ
  | low => 1
  | mid => 0
  | high => 1

/-- Three independent contrast generators at each fixed C dose. -/
def buildCube (k x y : Dose → ℝ) : Cube := fun a b c =>
  k c * signedEndpoint a * signedEndpoint b + x c * endpointIndicator a + y c * endpointIndicator b

theorem arbitrary_slice_components_realized (k x y : Dose → ℝ) (c : Dose) :
    coupling (slice (buildCube k x y) c) = k c ∧
    marginalX (slice (buildCube k x y) c) = x c ∧
    marginalY (slice (buildCube k x y) c) = y c := by
  refine ⟨?_, ?_, ?_⟩
  · norm_num [coupling, slice, buildCube, interaction, signedEndpoint, endpointIndicator]
    ring
  · norm_num [marginalX, slice, buildCube, centeringA, cellsEE, cellsCE, cellsEC, cellsCC,
      productCorners, edgeMean, diagonal, signedEndpoint, endpointIndicator]
    ring
  · norm_num [marginalY, slice, buildCube, centeringB, cellsEE, cellsCE, cellsEC, cellsCC,
      productCorners, edgeMean, diagonal, signedEndpoint, endpointIndicator]
    ring

def hiddenChange (k transfer : Dose → ℝ) : Cube :=
  buildCube k (fun c => -k c / 2 + transfer c) (fun c => -k c / 2 - transfer c)

theorem hidden_change_diagonal_zero (k transfer : Dose → ℝ) (a c : Dose) :
    hiddenChange k transfer a a c = 0 := by
  cases a <;> norm_num [hiddenChange, buildCube, signedEndpoint, endpointIndicator] <;> ring

/-- The whole original 3 x 3 response remains fixed while signed nested terms vary. -/
theorem same_complete_collapsed_grid_allows_nested_reallocations
    (f : Cube) (k transfer : Dose → ℝ) :
    let f' : Cube := fun a b c => f a b c + hiddenChange k transfer a b c
    collapsed f' = collapsed f ∧
      ∀ c, coupling (slice f' c) = coupling (slice f c) + k c ∧
        marginalX (slice f' c) = marginalX (slice f c) - k c / 2 + transfer c ∧
        marginalY (slice f' c) = marginalY (slice f c) - k c / 2 - transfer c := by
  dsimp only
  constructor
  · funext a c
    change f a a c + hiddenChange k transfer a a c = f a a c
    rw [hidden_change_diagonal_zero, add_zero]
  · intro c
    refine ⟨?_, ?_, ?_⟩
    · norm_num [coupling, slice, hiddenChange, buildCube, interaction, signedEndpoint, endpointIndicator]
      ring
    · norm_num [marginalX, slice, hiddenChange, buildCube, centeringA, cellsEE, cellsCE, cellsEC, cellsCC,
        productCorners, edgeMean, diagonal, signedEndpoint, endpointIndicator]
      ring
    · norm_num [marginalY, slice, hiddenChange, buildCube, centeringB, cellsEE, cellsCE, cellsEC, cellsCC,
        productCorners, edgeMean, diagonal, signedEndpoint, endpointIndicator]
      ring

/-- Even observing all nine responses at C's midpoint, in addition to the
original nine tied responses, leaves the pooled code coupling unconstrained. -/
theorem same_collapsed_and_midpoint_allow_any_pooled_coupling (f : Cube) (shift : ℝ) :
    ∃ g : Cube, collapsed g = collapsed f ∧ slice g mid = slice f mid ∧
      pooledCoupling g = pooledCoupling f + shift := by
  let k : Dose → ℝ := fun c => if c = mid then 0 else 2 * shift
  let g : Cube := fun a b c => f a b c + hiddenChange k (fun _ => 0) a b c
  have h := same_complete_collapsed_grid_allows_nested_reallocations f k (fun _ => 0)
  change collapsed g = collapsed f ∧ _ at h
  refine ⟨g, h.1, ?_, ?_⟩
  · funext a b
    change f a b mid + hiddenChange k (fun _ => 0) a b mid = f a b mid
    simp [hiddenChange, buildCube, k]
  · have hk (c : Dose) : coupling (slice g c) = coupling (slice f c) + k c :=
      (h.2 c).1
    simp only [pooledCoupling, pool, edgeMean, diagonal, hk, k, if_pos rfl,
      if_neg (show low ≠ mid by decide), if_neg (show high ≠ mid by decide)]
    ring

/-- Changing the endpoint code-code interaction across C is a selected
three-way finite contrast. -/
theorem coupling_change_is_three_way_difference (f : Cube) (c d : Dose) :
    coupling (slice f d) - coupling (slice f c) =
      interaction (f low low d - f low low c) (f low high d - f low high c)
        (f high low d - f high low c) (f high high d - f high high c) / 4 := by
  unfold coupling slice interaction
  ring

theorem pairwise_additive_cube_has_no_code_coupling_moderation (f : Cube)
    (xy xc yc : Grid) (representation : ∀ a b c, f a b c = xy a b + xc a c + yc b c)
    (c d : Dose) : coupling (slice f d) = coupling (slice f c) := by
  simp only [coupling, slice, interaction, representation]
  ring

def choiceExample : Cube :=
  buildCube (fun c => if c = mid then 2 else -4) (fun _ => 3) (fun _ => -1)

/-- A positive midpoint interaction and a positive pooled group A can coexist with a
negative pooled interaction and opposite marginal signs. -/
theorem midpoint_and_pooled_signs_can_differ :
    coupling (slice choiceExample mid) = 2 ∧ pooledCoupling choiceExample = -1 ∧
      pooledCenterX choiceExample = 3 ∧ pooledCenterY choiceExample = -1 ∧
        marginalX (collapsed choiceExample) = 1 := by
  have components (c : Dose) := arbitrary_slice_components_realized
    (fun c => if c = mid then 2 else -4) (fun _ => 3) (fun _ => -1) c
  have hk (c : Dose) : coupling (slice choiceExample c) = if c = mid then 2 else -4 :=
    (components c).1
  have hx (c : Dose) : marginalX (slice choiceExample c) = 3 := (components c).2.1
  have hy (c : Dose) : marginalY (slice choiceExample c) = -1 := (components c).2.2
  rw [nested_group_A]
  norm_num [pooledCoupling, pooledCenterX, pooledCenterY, pool, edgeMean, diagonal, hk, hx, hy,
    show low ≠ mid by decide, show high ≠ mid by decide]

def ternaryCornerOnly : Cube := fun a b c =>
  endpointIndicator a * endpointIndicator b * endpointIndicator c

/-- X's three-player Shapley formula for independently setting each player to its
endpoint law (true) or centered law (false). -/
def flatX (v : Bool → Bool → Bool → ℝ) : ℝ :=
  (v true false false - v false false false) / 3 +
  ((v true true false - v false true false) + (v true false true - v false false true)) / 6 +
  (v true true true - v false true true) / 3

def unanimousLawGame (x y c : Bool) : ℝ := if x && y && c then 1 else 0

theorem grouped_centering_differs_from_flat_shapley :
    pooledCoupling ternaryCornerOnly = 0 ∧
      pooledCenterX ternaryCornerOnly = 1/4 ∧ pooledCenterY ternaryCornerOnly = 1/4 ∧
      marginalY (collapsed ternaryCornerOnly) = 1/2 ∧ flatX unanimousLawGame = 1/3 := by
  norm_num [pooledCoupling, pooledCenterX, pooledCenterY, pool, edgeMean, coupling, marginalX, marginalY,
    centeringA, centeringB, cellsEE, cellsCE, cellsEC, cellsCC, diagonal, interaction, productCorners,
    collapsed, slice, ternaryCornerOnly, endpointIndicator, flatX, unanimousLawGame]

end

end KAM.NestedMenuDecomposition
