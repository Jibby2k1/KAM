import Lean
import Mathlib.Order.Filter.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

open Lean Elab Command

set_option warningAsError true

namespace StatementTransportCanary

universe u v

theorem left {α : Type u} (x : α) : x = x := rfl
theorem right {β : Type v} (y : β) : y = y := rfl
theorem different {β : Type v} (y z : β) (_ : y = z) : y = z := ‹y = z›

end StatementTransportCanary

private def tagged (tag : String) (fields : List String) : String :=
  "(" ++ String.intercalate " " (tag :: fields) ++ ")"

private def quoteName (name : Name) : String :=
  (toJson name.toString).compress

private partial def exportLevel (params : List Name) (level : Level) : Except String String :=
  match level with
  | .zero => pure "0"
  | .succ l => do pure (tagged "succ" [← exportLevel params l])
  | .max a b => do pure (tagged "max" [← exportLevel params a, ← exportLevel params b])
  | .imax a b => do pure (tagged "imax" [← exportLevel params a, ← exportLevel params b])
  | .param n => do
    let k := params.idxOf n
    if k < params.length then pure (tagged "u" [toString k]) else throw "unbound universe parameter"
  | .mvar _ => throw "open universe metavariable"

private def binderLabel : BinderInfo → String
  | .default => "explicit"
  | .implicit => "implicit"
  | .strictImplicit => "strict-implicit"
  | .instImplicit => "instance"

private partial def exportType (params : List Name) (e : Expr) : Except String String :=
  match e with
  | .bvar i => pure (tagged "var" [toString i])
  | .fvar _ | .mvar _ => throw "open declaration type"
  | .sort u => do pure (tagged "sort" [← exportLevel params u])
  | .const n lv => do
    let universes ← lv.mapM (exportLevel params)
    pure (tagged "const" (quoteName n :: universes))
  | .app f v => do pure (tagged "app" [← exportType params f, ← exportType params v])
  | .lam _ d b info => do pure (tagged "lambda" [binderLabel info, ← exportType params d, ← exportType params b])
  | .forallE _ d b info => do pure (tagged "forall" [binderLabel info, ← exportType params d, ← exportType params b])
  | .letE _ t v b _ => do pure (tagged "let" [← exportType params t, ← exportType params v, ← exportType params b])
  | .lit (.natVal n) => pure (tagged "nat" [toString n])
  | .lit (.strVal s) => pure (tagged "string" [(toJson s).compress])
  | .mdata _ b => exportType params b
  | .proj n idx b => do pure (tagged "project" [quoteName n, toString idx, ← exportType params b])

private def readType (env : Environment) (name : Name) : CommandElabM String := do
  let some (.thmInfo value) := env.find? name
    | throwError "the selected public theorem is unavailable"
  match exportType value.levelParams value.type with
  | .ok s => return s
  | .error err => throwError "type projection failed: {err}"

run_cmd do
  let env ← getEnv
  let a ← readType env `StatementTransportCanary.left
  let b ← readType env `StatementTransportCanary.right
  let c ← readType env `StatementTransportCanary.different
  unless a == b && a != c do
    throwError "the generated normalized-type test failed"
  let some requested ← IO.getEnv "KAM_STATEMENT_ONLY_IDS"
    | throwError "missing private input ID manifest"
  let payload ← IO.FS.readFile requested
  let data : Except String (List String) := Json.parse payload >>= fromJson?
  let .ok names := data | throwError "invalid private input ID manifest"
  IO.println "TYPE_CANARY 2"
  for inputName in names do
    let n := inputName.toName
    unless ((`Filter).isPrefixOf n || (`Matrix).isPrefixOf n) && !n.isInternalOrNum do
      throwError "unexpected origin namespace"
    let stateFree ← readType env n
    IO.println ("TYPE " ++ (toJson (inputName, stateFree)).compress)
