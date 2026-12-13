"""Preserve frozen analysis, allow exactly the prelaunch removal of Bala."""
import runpy,sys
from pathlib import Path
import replay
from hashlib import sha256
old=Path('../xpiececountmix-v1')
name='admit_capacity.py'
h=replay.manifest(old/'RUN.sha256')[name]
assert sha256((old/name).read_bytes()).hexdigest()==h
expected=(old/name).read_text().replace("accounts=['bala1s',","accounts=[").replace("assert slots.count('bala1s')<=max(0,2-mine['bala1s'])","assert 'bala1s' not in slots")
assert Path(name).read_bytes()==expected.encode()
assert sha256(Path(name).read_bytes()).hexdigest()==replay.manifest(Path('RUN.sha256'))[name]
assert all(line.split('|')[3] in ('uf-sps','uf-dsi','joel.harley') for line in Path('receipts/base.accounting').read_text().splitlines())
text=Path('replay.py').read_text()
assert text.count("('run.py','PLAN.md','cut.sbatch','mix.py')")==1
exec(compile(text.replace("('run.py','PLAN.md','cut.sbatch','mix.py')","('run.py','PLAN.md','cut.sbatch','mix.py','admit_capacity.py')"),'replay_dispatch_checked.py','exec'),vars(replay))
assert sys.argv[1:] in (['infer.py'],['audit_gradient.py'])
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
