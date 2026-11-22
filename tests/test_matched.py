"""Check the capped recursion against direct summation over all one million paths."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from adb_joint_loss import (BENCHMARK_EXACT_PRINTED, PERIL_STATES, exact_targets,
                            make_model, make_proposals, matched_errors, tail_density)

totals = (PERIL_STATES[:, None, None] + PERIL_STATES[None, :, None]
          + PERIL_STATES[None, None, :])
exhausted = np.all(totals >= [4, 4, 1, 1], axis=-1)
for scenario in BENCHMARK_EXACT_PRINTED:
    model = make_model(scenario)
    p = model['annual']
    event = exact_targets(model)[0][-1]
    basic, tt, _ = make_proposals(model)
    density = tail_density(model)
    dense = 0.2 * p + 0.8 * density / density.sum()
    proposals = dict(mc=p, importance=basic, dense_tail=dense, tt_guided=tt)
    for row in matched_errors(model, event, proposals, 16384):
        weights = p**2 / proposals[row['method']]
        direct = np.einsum('i,j,k,ijk->', weights, weights, weights, exhausted)
        np.testing.assert_allclose(row['second_moment'], direct, rtol=1e-11, atol=0)
        if row['method'] == 'mc':
            np.testing.assert_allclose(row['relative_rmse_exact'],
                                       np.sqrt((1 / event - 1) / 16384))
    print('PASS matched second moments', scenario)
