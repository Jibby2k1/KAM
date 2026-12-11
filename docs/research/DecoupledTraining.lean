namespace DecoupledTraining

variable {Body Head Batch Output : Type}

/-- Body state includes parameters, moments, counters and all state used by its update. -/
def separatedStep (nativeStep : Body → Batch → Body)
    (headStep : Body → Head → Batch → Head) (state : Body × Head) (batch : Batch) : Body × Head :=
  (nativeStep state.1 batch, headStep state.1 state.2 batch)

/-- Identical native transition and batch order preserve the full native state at any age. -/
theorem body_trajectory (nativeStep : Body → Batch → Body)
    (headStep : Body → Head → Batch → Head) (batches : List Batch) (state : Body × Head) :
    (batches.foldl (separatedStep nativeStep headStep) state).1 =
      batches.foldl nativeStep state.1 := by
  induction batches generalizing state with
  | nil => rfl
  | cons batch rest ih =>
      exact ih (separatedStep nativeStep headStep state batch)

/-- A deterministic native prediction sees the same final decoder state. -/
theorem body_observation (nativeStep : Body → Batch → Body)
    (headStep : Body → Head → Batch → Head) (observe : Body → Output)
    (batches : List Batch) (state : Body × Head) :
    observe (batches.foldl (separatedStep nativeStep headStep) state).1 =
      observe (batches.foldl nativeStep state.1) :=
  congrArg observe (body_trajectory nativeStep headStep batches state)

#print axioms body_trajectory
#print axioms body_observation

end DecoupledTraining
