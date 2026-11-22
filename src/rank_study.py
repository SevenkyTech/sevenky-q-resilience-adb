"""Compute model-based IID errors by rank and verify the separate-peril exact control."""
import csv
from pathlib import Path
import numpy as np
from adb_joint_loss import (BENCHMARK_EXACT_PRINTED, EQ_STATES, exact_targets,
                            make_model, make_proposals, matched_errors)


def capped_terminal(annual, states, caps):
    lookup = {tuple(state): i for i, state in enumerate(states)}
    transition = np.array([[lookup[tuple(np.minimum(x+y, caps))] for y in states]
                           for x in states])
    mass = np.zeros_like(annual)
    mass[0] = 1.
    for _ in range(3):
        mass = np.bincount(transition.ravel(), weights=np.outer(mass, annual).ravel(),
                           minlength=len(states))
    return mass[-1]


def main():
    rows = []
    for scenario in BENCHMARK_EXACT_PRINTED:
        model = make_model(scenario)
        exact = exact_targets(model)[0][-1]
        quake = capped_terminal(model['earthquake_annual'], EQ_STATES, [4, 4])
        rain = capped_terminal(model['rain_annual'], np.array([[0,0],[0,1],[1,0],[1,1]]), [1,1])
        np.testing.assert_allclose(quake * rain, exact, rtol=1e-11, atol=0)
        for rank in (1, 2, 3, 4):
            _, proposal, diagnostics = make_proposals(model, tt_rank=rank)
            row = matched_errors(model, exact, {'tt_guided': proposal}, 16384)[0]
            row.update(rank_cap=rank, core_entries=diagnostics['tt_parameters'],
                       factorized_exact=quake * rain)
            rows.append(row)
    path = Path(__file__).resolve().parents[1] / 'results' / 'rank_study.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
