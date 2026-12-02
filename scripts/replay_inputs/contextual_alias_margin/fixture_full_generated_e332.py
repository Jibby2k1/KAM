"""One full independent generated 384-context profile through the CPU runner."""

import json
from time import monotonic

from fixture_runner_e332 import independent_panel
from margins_e332 import build_views
from run_e332 import engine, panel_run


def main():
    p,cfg,source,reader,_,_,base = engine()
    old=cfg.old
    old.runtime(p,"cpu")
    model=old.make(p,332269,"bank-qk-silu","cpu").eval().requires_grad_(False)
    x,y=independent_panel(p,source,48)
    views=build_views(x,y,ordinary=True)
    locations=source.positions_for_support(p,x,y)
    standalone=reader.summarize(reader.score(p,model,reader.tensor_deck(x,y,locations,"cpu"),"cpu"))
    prior=base.parameter_pin(model)
    output=panel_run(old,reader,base,model,views,x,y,locations.target,"cpu",monotonic(),expected=standalone)
    assert output["b64_forward_calls"]==336 and output["sampled_contexts"]==384
    assert output["exact_E322_reference_metrics_replayed"] is True and base.parameter_pin(model)==prior
    assert all(len(records)==12 and all(r["contexts"]==32 for r in records)
               for records in output["paired_component_reductions"].values())
    print(json.dumps({"generated_only":True,"width":48,"contexts":384,"b64_forwards":336,
                      "unordered_components":12,"native_answers_and_address_reference_exact":True,
                      "trained_or_held_reads":0,"native_gpu_executed":False},sort_keys=True,indent=2))


if __name__=="__main__":
    main()
