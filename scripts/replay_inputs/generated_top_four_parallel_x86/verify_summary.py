#!/usr/bin/env python3
"""Independently verify the public-generated aggregate and its scheduler receipt."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate(baseline, treatment):
    deltas=[a-b for a,b in zip(baseline,treatment,strict=True)]
    midpoint=median(deltas)
    jitter=median(abs(x-midpoint) for x in deltas)
    wins=sum(v>0 for v in deltas)
    return {'by_paired_block_us':deltas,'median_us':midpoint,'paired_saving_MAD_us':jitter,
            'positive_blocks':wins,'clears_operational_jitter':wins>=9 and midpoint>2*jitter,
            'fraction_of_native_wall_median':midpoint/median(baseline)}


def verify(summary, receipt, lockpath, proposalpath, job):
    r,lock,proposal=(json.loads(path.read_bytes()) for path in (summary,lockpath,proposalpath))
    assert r['manifest_sha256']==hash_file(lockpath) and hash_file(proposalpath)==lock['proposal_sha256']
    assert r['protocol']==lock['protocol'] and r['mode']=='run' and r['runtime']==lock['runtime']
    row=list(csv.DictReader(io.StringIO(receipt.read_text()),delimiter='|'))
    assert len(row)==1
    row=row[0]
    assert (row['JobID'],row['State'],row['ExitCode'])==(job,'COMPLETED','0:0')
    assert row['Account'] in ('uf-sps','uf-dsi') and row['Partition']=='hpg-turin'
    alloc=dict(x.split('=') for x in row['AllocTRES'].split(','))
    assert not any('gpu' in key for key in alloc) and alloc['cpu']=='2' and alloc['node']=='1'
    placed=r['placement']
    assert all(placed['checks'].values()) and placed['cpu_model']==lock['cpu_model']
    assert placed['node'].split('.',1)[0]==row['NodeList'].split('.',1)[0] and placed['slurm_job_id']==job
    alloc_mask=placed['cpu_mask']; cpus=placed['cpu_topology']
    assert len(cpus)==2 and cpus[0]['core']!=cpus[1]['core'] and cpus[0]['numa']==cpus[1]['numa'] and cpus[0]['socket']==cpus[1]['socket']
    assert [r['linux_caller_cpu'],r['linux_helper_cpu']]==alloc_mask
    assert r['direct_fixture']['direct_case_count']==41
    assert r['direct_fixture']['strict_values_and_signed_zero_gradients'] and r['direct_fixture']['whole_batch_first_failing_shard_reason_preserved']
    assert r['worker_fixtures']['floating_environment_switch_fixture']=='passed'
    assert r['worker_fixtures']['concurrent_callers_match_sequential_native_guard']
    assert set(r['rows'])==set(map(str,proposal['fresh_seeds']))
    arms=proposal['arms']; roll={}
    for seed,s in sorted(r['rows'].items()):
        assert int(seed)==s['seed'] and s['raw_generated_sha256']==proposal['generated_byte_hashes'][seed]
        assert len(s['native_same_slot_id_hash'])==64
        order=proposal['williams_order_per_seed'][seed]*proposal['williams_cycle_repeats']
        assert s['paired_block_orders']==order and len(order)==12
        n=proposal['warmup_steps']+proposal['timed_steps']
        assert s['audited_samples_exact']==n*(len(arms)-1)==228 and s['timed_final_states_exact']==len(order)*len(arms)==48
        assert sum(s['audit_dispatch_both_guards'].values())==n
        assert sum(s['timing_dispatch_both_guards'].values())==n*len(order)
        for key in ('affinity_after_audit','affinity_after_timings'):
            masks=s[key]; assert all(set(m['cpus']).issubset(alloc_mask) for m in masks)
            assert all(any(m['cpus']==[cpu] for m in masks) for cpu in alloc_mask)
        wall=s['wall_samples_us_per_update']; cpu=s['process_cpu_samples_us_per_update']
        for cells in (wall,cpu):
            assert set(cells)==set(arms) and all(len(c)==len(order) and all(math.isfinite(v) and v>0 for v in c) for c in cells.values())
        assert s['wall_medians_us']=={arm:median(v) for arm,v in wall.items()}
        recomputed={label:gate(wall[base],wall[variant]) for label,base,variant in (
            ('parallel_vs_native','native','parallel'),('parallel_vs_serial','serial','parallel'),
            ('serial_vs_native','native','serial'),('prerecorded_vs_native','native','known_indices'))}
        assert s['contrasts']==recomputed
        native=recomputed['parallel_vs_native']; serial=recomputed['parallel_vs_serial']
        decision=native['clears_operational_jitter'] and native['fraction_of_native_wall_median']>=.05 and serial['clears_operational_jitter']
        assert decision==s['meets_all_registered_speed_rules']
        roll[seed]={'passes':decision,'wall_medians_us':s['wall_medians_us'],
                    'contrasts':{label:{k:v for k,v in c.items() if k!='by_paired_block_us'} for label,c in recomputed.items()}}
    decision=all(s['passes'] for s in roll.values())
    assert r['all_seed_registered_speed_gate']==decision
    return {'job':job,'scheduler':row,'sha256':hash_file(summary),'manifest_sha256':hash_file(lockpath),
            'selector_sha256':r['selector_binary_sha256'],'cpu_topology':cpus,'cpu_model':placed['cpu_model'],
            'checks':{'audited_comparisons':4*228,'timed_terminal_states':4*48,'direct_operator_cases':41},
            'all_seed_registered_speed_gate':decision,'by_seed':roll}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('job'); p.add_argument('summary',type=Path); p.add_argument('accounting',type=Path)
    p.add_argument('--stage',type=Path,default=HERE/'stage'); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    checked=verify(a.summary,a.accounting,a.stage/'manifest.json',a.stage/'candidate/proposed-timing-manifest.json',a.job)
    a.output.write_text(json.dumps(checked,sort_keys=True,indent=2,allow_nan=False)+'\n')
