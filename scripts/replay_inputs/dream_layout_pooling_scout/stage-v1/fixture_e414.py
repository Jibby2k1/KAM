"""Compare cross-layout and separate ready-barrier execution on generated scores."""
from importlib import import_module
from pathlib import Path
import json
import sys

from run_e414 import evaluate


class FakeReader:
    def timed(self, physical, width, mode):
        assert len(physical)==8 and mode.startswith("letter-")
        return [
            tuple((r["ordinal"]+1)*100 + int(letter)*10 + r["ordinal"] % 3
                  for letter in r["mode"][-3:])
            for r in physical], 0.002, None


class FakePolicy:
    def start(self, values, _beta, _radius):
        return tuple(values)

    def append(self, state, new):
        return (*state,new)

    def decide(self,state):
        steps=len(state)
        cutoff=3+(int(state[0][0])//100)%4
        return (2,steps) if steps==cutoff else None


def main(e384,e405):
    sys.path.extend([str(e384),str(e405)])
    source,parent=map(import_module,("run_e384","run_e405"))
    assert Path(source.__file__).parent==e384 and Path(parent.__file__).parent==e405
    ids=list(range(23))
    bins={}
    for view,mode in enumerate(source.LAYOUTS):
        for i in ids:
            width=64 if i%3 else 128
            visible=(i+view)%5==0
            length=width if visible or i%2==0 else width-(i%7+1)
            row={"ordinal":i,"mode":mode,"tokens":[128000]*length}
            bins[i,mode]=width,row,visible
    source.read_layout=lambda rd,bn,ords,mode,clock:parent.layout(source,rd,bn,ords,mode,clock)
    clocks={}
    for arm in ("six","staged"):
        args=(FakeReader(),bins,arm,ids,FakePolicy(),None,None)
        separate=source.evaluate(*args)
        pooled=evaluate(source,parent,*args)
        assert separate[:2]==pooled[:2] and set(pooled[1])==set(ids)
        assert pooled[2]["forwards"]<separate[2]["forwards"]
        clocks[arm]=[separate[2]["forwards"],pooled[2]["forwards"]]
    print(json.dumps({"generated_only":True,"caps_and_stop_replay_exact":True,"forwards":clocks},sort_keys=True))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
