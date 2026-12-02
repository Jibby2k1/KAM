"""Verify that all four timing cells and the declared worst-case resource gates must pass."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from run_generated_timing import decision
from source_qualify import LOCK, write


cfg=json.loads(LOCK.read_bytes())
shape={'intervals':[{'wall_seconds':.65,'steps':32,'labels_per_wall_second':65536/.65} for _ in range(3)],
       'startup_seconds':2.,'evaluation_shape_probe':{'wall_seconds':.25},
       'generated_synced_optimizer_closeout':{'wall_seconds':1.},'peak':{'a':112,'r':276}}
entries={k:{'streamed':deepcopy(shape),'resident':deepcopy(shape)} for k in cfg['cells']}
yes=decision(entries,cfg)
expected=120+1.25*4*(2+(.65/32)*4883+7*1.25)
assert yes['generated_admitted'] and abs(yes['full_serial_four_cell_seed_projection_s']-expected)<1e-12
slower=deepcopy(entries)
one=slower['key']['streamed']['intervals'][0]
one.update(wall_seconds=.9,labels_per_wall_second=65536/.9)
assert not decision(slower,cfg)['generated_admitted']
peak=deepcopy(entries)
peak['query']['resident']['peak']['r']=cfg['timing']['peak_allocated_or_reserved_bytes']+1
assert not decision(peak,cfg)['generated_admitted']
io=deepcopy(entries)
io['both']['streamed']['generated_synced_optimizer_closeout']['wall_seconds']=50
assert not decision(io,cfg)['generated_admitted']
try:
    decision({k:v for k,v in entries.items() if k!='key'},cfg)
except ValueError:
    pass
else:
    raise AssertionError('Incomplete four-arm resource denominator was accepted')
print(write(Path(sys.argv[1]),{'passed':True,'four_arm_equation_verified':True,'slowest_streamed_update_gate_verified':True,
                              'peak_memory_gate_verified':True,'slow_checkpoint_io_failed_in_total_projection':True,
                              'missing_arm_rejected':True,
                              'no_native_data_or_hardware_access':True}))
