import GroupedSoftmax
import Mathlib.Analysis.Convex.Hull

namespace KAM.ExposedKeyWrite

variable {K G V : Type*} [AddCommGroup K] [Module ℝ K]

def keyHull (keys : G → K) (E : Finset G) : Set K :=
  convexHull ℝ (keys '' (E : Set G))

theorem deleting_redundant_key (keys : G → K) (E : Finset G) (g : G) [DecidableEq G]
    (redundant : keys g ∈ keyHull keys (E.erase g)) :
    keyHull keys E = keyHull keys (E.erase g) := by
  apply Set.Subset.antisymm
  · apply convexHull_min _ (convex_convexHull _ _)
    rintro _ ⟨j,hj,rfl⟩
    by_cases same : j=g
    · simpa only [same] using redundant
    · exact subset_convexHull ℝ _ (Set.mem_image_of_mem _ (Finset.mem_erase.mpr ⟨same,hj⟩))
  · exact convexHull_mono (Set.image_mono (Finset.erase_subset _ _))

/-- Finite deletion produces a hull-generating set with no removable generator. -/
theorem irredundant_key_hull_cover (keys : G → K) (E : Finset G) [DecidableEq G] :
    ∃ S : Finset G, S ⊆ E ∧ keyHull keys S = keyHull keys E ∧
      ∀ g ∈ S, keys g ∉ keyHull keys (S.erase g) := by
  classical
  refine Finset.strongInductionOn E ?_
  intro E recur
  by_cases deletion : ∃ g ∈ E, keys g ∈ keyHull keys (E.erase g)
  · obtain ⟨g,mem,redundant⟩ := deletion
    obtain ⟨S,subset,hull,irred⟩ := recur _ (Finset.erase_ssubset mem)
    exact ⟨S,subset.trans (Finset.erase_subset _ _),hull.trans (deleting_redundant_key keys E g redundant).symm,irred⟩
  · exact ⟨E,fun _ mem => mem,rfl,fun g mem res => deletion ⟨g,mem,res⟩⟩

theorem hull_cover_contains_linear_score_maximizer (keys : G → K) (E : Finset G)
    (hE : E.Nonempty) (covered : ∀ g, keys g ∈ keyHull keys E) (q : K →ₗ[ℝ] ℝ) :
    ∃ g ∈ E, ∀ j, q (keys j) ≤ q (keys g) := by
  obtain ⟨g,hg,chosen⟩ := Finset.exists_max_image E (fun j => q (keys j)) hE
  refine ⟨g,hg,?_⟩
  have cover : keyHull keys E ⊆ {k | q k ≤ q (keys g)} := by
    apply convexHull_min _ (convex_halfSpace_le q.isLinear _)
    rintro _ ⟨j,hj,rfl⟩
    exact chosen _ hj
  exact fun j => cover (covered j)

theorem strictly_exposed_key_is_in_every_hull_cover (keys : G → K) (E : Finset G)
    (hE : E.Nonempty) (covered : ∀ g, keys g ∈ keyHull keys E) (g : G) (q : K →ₗ[ℝ] ℝ)
    (strict : ∀ j, j ≠ g → q (keys j) < q (keys g)) : g ∈ E := by
  obtain ⟨j,mem,maximum⟩ := hull_cover_contains_linear_score_maximizer keys E hE covered q
  by_cases eq : j=g
  · simpa only [eq] using mem
  · exact False.elim ((not_lt_of_ge (maximum g)) (strict j eq))

variable [Fintype G] [AddCommGroup V] [Module ℝ V]

/-- The same payoff gap applies to every finite query in the whole linear score family. -/
theorem hull_cover_global_exposed_value_bound (keys : G → K) (E : Finset G)
    (hE : E.Nonempty) (covered : ∀ g, keys g ∈ keyHull keys E)
    (w : G → ℝ) (positive : ∀ g, 0 < w g) (v : G → V) (a : V →ₗ[ℝ] ℝ)
    (m : ℝ) (upper : ∀ g, a (v g) ≤ m) (q : K →ₗ[ℝ] ℝ) :
    a (write w (fun j => q (keys j)) v) ≤ m-exposedDeficit w (fun j => a (v j)) m E hE :=
  exposed_value_write_upper w _ v a positive m upper E hE
    (hull_cover_contains_linear_score_maximizer keys E hE covered q)

theorem hull_cover_excludes_unexposed_value_extreme (keys : G → K) (E : Finset G)
    (hE : E.Nonempty) (covered : ∀ g, keys g ∈ keyHull keys E)
    (w : G → ℝ) (positive : ∀ g, 0 < w g) (v : G → V) (a : V →ₗ[ℝ] ℝ)
    (m : ℝ) (upper : ∀ g, a (v g) ≤ m) (strict : ∀ g ∈ E, a (v g) < m) :
    ∃ δ > 0, ∀ q : K →ₗ[ℝ] ℝ, a (write w (fun j => q (keys j)) v) ≤ m-δ :=
  ⟨_,exposed_deficit_strict w _ positive m E hE strict,
    fun q => hull_cover_global_exposed_value_bound keys E hE covered w positive v a m upper q⟩

end KAM.ExposedKeyWrite
