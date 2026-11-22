"""Regression checks versus rounded Table 5 and invariants."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from adb_joint_loss import make_model, exact_targets, make_proposals, tensor_train_svd,tt_reconstruct, BENCHMARK_EXACT_PRINTED


def run_tests():
    for name,reference in BENCHMARK_EXACT_PRINTED.items():
        model=make_model(name); actual,_=exact_targets(model)
        # Table 5 reports 2 decimal millions, 3 decimal percentage or 4 decimal pct,
        # and whole dollars. Differing rounded rate parameters can introduce small deltas.
        tolerances=[15000,.00003,.00003,150.,8e-7]
        for k,(v,exp,tol) in enumerate(zip(actual,reference,tolerances)):
            assert abs(v-exp)<tol,(name,k,v,exp)
        q1,q2,diag=make_proposals(model,2)
        assert np.all(q1>0) and np.all(q2>0)
        assert np.isclose(q1.sum(),1) and np.isclose(q2.sum(),1)
        assert diag['tt_parameters']>0
        print('PASS',name, 'exact loss',int(actual[0]),'both exhausted',float(actual[-1]))
    x=np.arange(100,dtype=float).reshape(5,5,2,2)
    cs=tensor_train_svd(x,rank_cap=5)
    assert np.allclose(x,tt_reconstruct(cs))
    print('PASS TT full-rank reconstruction')

if __name__=='__main__':run_tests()
