"""Deterministic numerical receipt with timing deliberately outside the fixture pin."""
import json

from bench_e465 import process


if __name__=='__main__':
    data=process('cpu','fixture',1,None)
    proof=data['fixture_and_cost_canary']
    for cell in proof['canary_cost'].values():
        cell.pop('host_callback_round_trip_s')
    print(json.dumps({'generated_only':True,'passed':data['passed'],'runtime':data['runtime'],
                      'numerical_fixture':proof},sort_keys=True,separators=(',',':'),allow_nan=False))
