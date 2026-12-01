import Lean
import Mathlib.Data.List.Rotate
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Data.Finset.Powerset

open Lean Elab Command

set_option warningAsError true
set_option maxHeartbeats 3000000

namespace PremiseSourceCanary

theorem witness : True := True.intro

theorem unused : ∀ n : Nat, n = n := fun _ => rfl

theorem target (_ : unused = unused) : True := witness

end PremiseSourceCanary

/-- Separate proof-term recursion for checking Lean's cached FoldConsts traversal. -/
private partial def scan (e : Expr) (found : NameSet) : NameSet :=
  match e with
  | .const n _ => found.insert n
  | .app a b => scan b (scan a found)
  | .lam _ d b _ => scan b (scan d found)
  | .forallE _ d b _ => scan b (scan d found)
  | .letE _ t v b _ => scan b (scan v (scan t found))
  | .mdata _ b => scan b found
  | .proj _ _ b => scan b found
  | _ => found

private partial def nodes (e : Expr) : Nat :=
  match e with
  | .app a b => 1 + nodes a + nodes b
  | .lam _ d b _ => 1 + nodes d + nodes b
  | .forallE _ d b _ => 1 + nodes d + nodes b
  | .letE _ t v b _ => 1 + nodes t + nodes v + nodes b
  | .mdata _ b => nodes b
  | .proj _ _ b => 1 + nodes b
  | _ => 1

private partial def leadBinders (e : Expr) : Nat :=
  match e with
  | .forallE _ _ b _ => 1 + leadBinders b
  | .mdata _ b => leadBinders b
  | _ => 0

private def propHead (e : Expr) : String :=
  match e.getForallBody.getAppFn with
  | .const n _ => n.toString
  | .bvar _ => "__bound"
  | .fvar _ => "__free"
  | _ => "__other"

private def family : Array (Name × Name) :=
  #[(`Mathlib.Data.List.Rotate, `List),
    (`Mathlib.Data.Nat.Choose.Basic, `Nat),
    (`Mathlib.Data.Finset.Powerset, `Finset)]

private def moduleOf (env : Environment) (n : Name) : Name :=
  match env.getModuleIdxFor? n with
  | some i => env.allImportedModuleNames[i.toNat]!
  | none => env.mainModule

private def assertScan (e : Expr) : CommandElabM Unit := do
  let built := e.getUsedConstantsAsSet
  let manual := scan e {}
  unless (built.toList.all manual.contains) && (manual.toList.all built.contains) do
    throwError "independent exact Expr constant traversals found distinct sets"

private def theoremRefs (env : Environment) (e : Expr) : Array (String × String) :=
  (e.getUsedConstants.filterMap fun dependency =>
    match env.find? dependency with
    | some (.thmInfo _) => some (dependency.toString, (moduleOf env dependency).toString)
    | _ => none).qsort (fun a b => a.1 < b.1)

structure Output where
  name : String
  origin : String
  leadingBinders : Nat
  expressionNodes : Nat
  head : String
  exactProofTheorems : Array (String × String)
  exactTypeTheorems : Array (String × String)
  axioms : Array String
  deriving ToJson

run_cmd do
  let env ← getEnv
  let some (.thmInfo target) := env.find? `PremiseSourceCanary.target
    | throwError "generated checked target unavailable"
  assertScan target.value
  assertScan target.type
  let proof := target.value.getUsedConstantsAsSet
  let typ := target.type.getUsedConstantsAsSet
  unless proof.contains `PremiseSourceCanary.witness && !typ.contains `PremiseSourceCanary.witness do
    throwError "direct proof witness was absent"
  unless proof.contains `PremiseSourceCanary.unused && typ.contains `PremiseSourceCanary.unused do
    throwError "canary did not exercise statement-present exclusion"
  unless !proof.contains `Nat.add_comm && !typ.contains `Nat.add_comm do
    throwError "distinct unused theorem was unexpectedly present"
  IO.println ("CANARY " ++ (toJson (3 : Nat)).compress)
  let constants := env.constants.toList.toArray.qsort (fun a b => a.1.toString < b.1.toString)
  for (name, decl) in constants do
    let .thmInfo theoremValue := decl | continue
    if name.isInternalOrNum || isPrivateName name then continue
    let origin := moduleOf env name
    unless family.any (fun (modName, nspace) => modName == origin && nspace.isPrefixOf name) do
      continue
    assertScan theoremValue.value
    assertScan theoremValue.type
    let axioms ← collectAxioms name
    let output : Output := {
      name := name.toString
      origin := origin.toString
      leadingBinders := leadBinders theoremValue.type
      expressionNodes := nodes theoremValue.type
      head := propHead theoremValue.type
      exactProofTheorems := theoremRefs env theoremValue.value
      exactTypeTheorems := theoremRefs env theoremValue.type
      axioms := (axioms.map Name.toString).qsort (· < ·)
    }
    IO.println ("ROW " ++ (toJson output).compress)
