"""ADB Quantum Innovation Challenge: reproducible Phase-1 joint-loss prototype.

Sevenky Q-RESILIENCE, version 0.2, 2026-11-21.
Derived independently from the supplied seven-page ADB detailed challenge brief.
Contains an exact classical reference and sampling comparisons, including a
quantum-inspired tensor-train (TT) guided importance proposal. NO quantum hardware.

Use: python src/adb_joint_loss.py --samples 8192 --replicates 12 --output results
Dependencies: numpy, scipy, matplotlib (plotting in build_report.py).
"""
from __future__ import annotations
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.stats import qmc

PERIL_STATES = np.array([(a,b,r1,r2) for a in range(5) for b in range(5)
                         for r1 in range(2) for r2 in range(2)], dtype=np.int16)
STATE_TO_ID = {tuple(map(int, s)):i for i,s in enumerate(PERIL_STATES)}
TERM_TRANSITION = np.fromiter((STATE_TO_ID[tuple(map(int,np.minimum(
    s+t, [4,4,1,1])))] for s in PERIL_STATES for t in PERIL_STATES),
    dtype=np.int32, count=10000).reshape(100,100)
EQ_STATES = np.array([(a,b) for a in range(5) for b in range(5)],dtype=np.int16)
EQ_INDEX = {tuple(map(int,s)):i for i,s in enumerate(EQ_STATES)}
RATE_K = np.array([.016147,.005498,.006215,.011743], dtype=float)
RATE_T = np.array([.022711,.004020,.002915,.010395], dtype=float)
BENCHMARK_EXACT_PRINTED = {
    'adb-base':[10.06e6,.04414,.01205,282355.,.000032],
    'adb-independent':[10.06e6,.02716,.00719,171266.,.000004],
    'adb-common-shock':[10.06e6,.05053,.01607,385043.,.000044],
    'adb-rain-stress':[11.17e6,.07046,.01322,306286.,.000069],
    'adb-rain-cover':[9.97e6,.04414,.00700,170927.,.000032],
}
TARGET_NAMES = ['expected_principal_loss_usd','joint_attachment_probability',
    'portfolio_loss_gt_80m_probability','portfolio_stop_loss_usd',
    'both_bonds_exhausted_probability']


def make_model(scenario: str):
    assert scenario in BENCHMARK_EXACT_PRINTED, f'Unsupported scenario: {scenario}'
    a,b = RATE_K, RATE_T
    l1,l2=float(a.sum()),float(b.sum())
    m = 0.0 if scenario=='adb-independent' else (2.0 if scenario=='adb-common-shock' else 1.0)
    c=m*.5*(.075*l1+.074*l2)
    assert 0<=c<=min(l1,l2)
    generator=np.zeros((25,25),dtype=float)
    wa,wb=a/l1,b/l2
    for i,(x,y) in enumerate(EQ_STATES):
        for k in range(1,5):
            generator[i, EQ_INDEX[(min(int(x)+k,4),int(y))]] += (l1-c)*wa[k-1]
            generator[i, EQ_INDEX[(int(x),min(int(y)+k,4))]] += (l2-c)*wb[k-1]
            for j in range(1,5):
                generator[i, EQ_INDEX[(min(int(x)+k,4),min(int(y)+j,4))]] += c*wa[k-1]*wb[j-1]
        generator[i,i] -= (l1+l2-c)
    # Self transitions from capped states cancel against generator diagonal;
    # all row sums must remain zero for a valid finite-state CTMC.
    assert np.max(np.abs(generator.sum(axis=1)))<1e-13
    eq_annual=expm(generator)[0]

    # Rain-stress doubles Poisson *rates*, not annual trigger probabilities.
    mu=-np.log1p(-.02)
    if scenario=='adb-rain-stress': mu*=2
    shared_fraction=0.0 if scenario=='adb-independent' else .25
    cr=mu*shared_fraction
    p00=np.exp(-2*mu+cr)
    # ordering of rain (r1,r2): (0,0), (0,1), (1,0), (1,1)
    p10=np.exp(-mu)-p00
    p01=p10
    p11=1-p00-p01-p10
    rain=np.array([p00,p01,p10,p11])
    annual=np.kron(eq_annual,rain)
    assert np.min(annual)>=-1e-14
    assert abs(annual.sum()-1)<1e-11
    annual=np.maximum(annual,0); annual/=annual.sum()
    eq_limit=60e6 if scenario=='adb-rain-cover' else 70e6
    rain_limit=20e6 if scenario=='adb-rain-cover' else 10e6
    l_country1=PERIL_STATES[:,0]/4*eq_limit +PERIL_STATES[:,2]*rain_limit
    l_country2=PERIL_STATES[:,1]/4*eq_limit +PERIL_STATES[:,3]*rain_limit
    loss=l_country1+l_country2
    payoffs=np.column_stack([loss,
        ((l_country1>0)&(l_country2>0)).astype(float),
        (loss>80e6).astype(float),
        np.maximum(loss-80e6,0),
        ((l_country1>=80e6)&(l_country2>=80e6)).astype(float)])
    return {'scenario':scenario,'annual':annual,'earthquake_annual':eq_annual,
       'rain_annual':rain,'annual_no_payout':float(annual[0]),'loss1':l_country1,
       'loss2':l_country2,'payoffs':payoffs, 'limits':{'earthquake':eq_limit,'rain':rain_limit},
       'shared_eq_rate':c}


def exact_targets(model):
    annual=model['annual']; term=np.zeros(100);term[0]=1.0
    for _ in range(3):
        term=np.bincount(TERM_TRANSITION.ravel(),
            weights=(term[:,None]*annual[None,:]).ravel(),minlength=100)
    assert np.isclose(sum(term),1,atol=1e-12),f'sum={term.sum()}'
    return term @ model['payoffs'],term


def inverse_cdf(prob, uniform):
    cum=np.cumsum(prob,dtype=float);cum[-1]=1.
    return np.searchsorted(cum,uniform,side='right').astype(np.int32)


def path_terminal_states(annual_ids):
    # vectorized 3-year term update, cap earthquake steps at 4 and rainfall at 1.
    s=annual_ids[:,0]
    for j in range(1,3): s=TERM_TRANSITION[s,annual_ids[:,j]]
    return s


def tensor_train_svd(x,rank_cap=2):
    """TT-SVD for a 4-mode array; first and last bond ranks are 1.

    This is deterministic tensor-network compression, NOT a quantum circuit.
    May produce negative reconstructed entries at finite rank (projected to
    valid probability simplex downstream before importance sampling).
    """
    shape=x.shape;cores=[];mat=x.copy();r_prev=1
    for k in range(len(shape)-1):
        mat=mat.reshape(r_prev*shape[k],-1)
        u,s,vh=np.linalg.svd(mat,full_matrices=False)
        r=min(int(rank_cap),len(s))
        cores.append(u[:,:r].reshape(r_prev,shape[k],r))
        mat=s[:r,None]*vh[:r,:]
        r_prev=r
    cores.append(mat.reshape(r_prev,shape[-1],1))
    return cores


def tt_reconstruct(cores):
    out=cores[0]
    for core in cores[1:]:out=np.tensordot(out,core,axes=(-1,0))
    return out.reshape(tuple(int(c.shape[1]) for c in cores))


def tail_density(model, beta=2.4):
    z1=model['loss1']/80e6
    z2=model['loss2']/80e6
    score=np.exp(beta*(z1+z2))*(1.+12.*z1*z2)
    return model["annual"] * score


def make_proposals(model,tt_rank=2,tt_strength=.8,beta=2.4):
    p=model['annual']
    l=model['payoffs'][:,0]
    loss_tilt=np.maximum(l,0)
    q_basic=.5*p+.5*p*loss_tilt/max(float(p@loss_tilt),1.)
    q_basic/=q_basic.sum()

    # Tail score rewards severity in BOTH countries, not only total loss.
    # The target tensor is not exactly factorizable at small TT rank.
    density=tail_density(model,beta).reshape(5,5,2,2)
    cores=tensor_train_svd(density,rank_cap=tt_rank)
    reconstruction=tt_reconstruct(cores)
    raw=density.ravel()
    clipped=np.maximum(reconstruction.ravel(),0)
    if clipped.sum()<=0: raise ValueError('invalid TT reconstruction')
    q_tt_raw=clipped/clipped.sum()
    q_tt=(1-tt_strength)*p+tt_strength*q_tt_raw
    q_tt/=q_tt.sum()
    assert np.all(q_tt>0)
    # Include the baseline mixture cost and all tensor core sizes.
    diagnostics={'tt_rank_cap':int(tt_rank),
       'tt_bond_ranks':[int(c.shape[-1]) for c in cores[:-1]],
       'tt_parameters':int(sum(c.size for c in cores)),
       'full_tensor_entries':100,
       'tt_relative_l2_error_before_clipping':float(np.linalg.norm(reconstruction.ravel()-raw)/(np.linalg.norm(raw)+1e-100)),
       'tt_total_variation_distance_after_clipping':float(.5*np.abs(q_tt_raw-raw/raw.sum()).sum()),
       'tt_strength':float(tt_strength),'tt_beta':float(beta),
       'min_importance_proposal_probability':float(q_tt.min())}
    return q_basic,q_tt,diagnostics


def estimate_sample(model,n,rng,method,proposal=None):
    """One independent repetition. Sampling budget: n THREE-year paths.
    All estimators use exact likelihood ratios for unbiasedness; TT only guides q.
    """
    annual=model['annual'];p0=model['annual_no_payout'];time0=time.perf_counter()
    if method=='stratified':
        masses=(1-p0)*np.power(p0,np.arange(3))
        # near-Neyman allocation via masses; ensure each nonempty stratum.
        n_parts=np.maximum(1,np.floor(n*masses/masses.sum()).astype(int));n_parts[-1]+=n-int(n_parts.sum())
        out=np.zeros(5);rare_count=0
        conditional=annual.copy();conditional[0]=0;conditional/=conditional.sum()
        for year,(ns,weight) in enumerate(zip(n_parts,masses)):
            ids=inverse_cdf(annual,rng.random((ns,3)))
            ids[:,:year]=0
            ids[:,year]=inverse_cdf(conditional,rng.random(ns))
            values=model['payoffs'][path_terminal_states(ids)]
            out+=weight*values.mean(axis=0)
            rare_count+=int(np.sum(values[:,-1]>0))
        return out, time.perf_counter()-time0, float(n),rare_count
    elif method=='sobol':
        m=int(np.log2(n));assert 2**m==n,'Sobol requires power-of-two n'
        point=qmc.Sobol(d=3,scramble=True,seed=int(rng.integers(0,2**32-1)))
        ids=inverse_cdf(annual,point.random_base2(m=m))
        weights=np.ones(n)
    elif method=='mc':
        ids=inverse_cdf(annual,rng.random((n,3)))
        weights=np.ones(n)
    else:
        if proposal is None:raise ValueError('Proposal required')
        ids=inverse_cdf(proposal,rng.random((n,3)))
        weights=np.prod(annual[ids]/proposal[ids],axis=1)
    sample_vals=model['payoffs'][path_terminal_states(ids)]
    estimate=np.mean(sample_vals*weights[:,None],axis=0)
    ess=(weights.sum()**2)/(weights@weights) if (weights@weights)>0 else 0
    return estimate,time.perf_counter()-time0,float(ess),int(np.sum(sample_vals[:,-1]>0))


def matched_errors(model, exact_event, proposals, samples):
    """Exact IID weighted-indicator error via a three-year second-moment recursion."""
    annual = model['annual']
    indicator = model['payoffs'][:, -1]
    rows = []
    for name, proposal in proposals.items():
        second_weights = annual**2 / proposal
        mass = np.zeros_like(annual)
        mass[0] = 1
        for _ in range(3):
            mass = np.bincount(TERM_TRANSITION.ravel(),
                               weights=np.outer(mass, second_weights).ravel(),
                               minlength=annual.size)
        second = float(mass @ indicator)
        relative_rmse = np.sqrt((second / exact_event**2 - 1) / samples)
        rows.append(dict(scenario=model['scenario'], method=name, samples=samples,
                         event_probability=exact_event, second_moment=second,
                         relative_rmse_exact=relative_rmse))
    return rows


def run_all(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    scenarios=list(BENCHMARK_EXACT_PRINTED) if args.scenario=='all' else [args.scenario]
    methods=['mc','sobol','stratified','importance','tt_guided']
    matched_rows=[]
    exact_rows=[]; raw_rows=[];summ_rows=[];diag_rows=[]
    seed_seq=np.random.SeedSequence(args.seed)
    rngs=iter(np.random.default_rng(s) for s in seed_seq.spawn(len(scenarios)*len(methods)*args.replicates))
    for scenario in scenarios:
        model=make_model(scenario)
        exact,term=exact_targets(model)
        q_is,q_tt,diag=make_proposals(model,tt_rank=args.tt_rank)
        density = tail_density(model)
        dense = 0.2 * model['annual'] + 0.8 * density / density.sum()
        matched_rows.extend(matched_errors(model, exact[-1], {
            'mc': model['annual'], 'importance': q_is,
            'dense_tail': dense, 'tt_guided': q_tt}, args.samples))
        diag_rows.append({'scenario':scenario,**diag})
        for k,(name,estimate) in enumerate(zip(TARGET_NAMES,exact)):
            exact_rows.append({'scenario':scenario,'target':name,'exact':float(estimate),
             'adb_brief_rounded_reference':BENCHMARK_EXACT_PRINTED[scenario][k],
             'relative_discrepancy_vs_printed':float((estimate-BENCHMARK_EXACT_PRINTED[scenario][k])/BENCHMARK_EXACT_PRINTED[scenario][k])})
        for method in methods:
            estimates=[]; times=[];esss=[];hits=[]
            for rep in range(args.replicates):
                proposal=q_is if method=='importance' else (q_tt if method=='tt_guided' else None)
                estimates_rep,elapsed,ess,hit=estimate_sample(model,args.samples,next(rngs),method,proposal)
                estimates.append(estimates_rep);times.append(elapsed);esss.append(ess);hits.append(hit)
                for k,target in enumerate(TARGET_NAMES):
                    raw_rows.append({'scenario':scenario,'method':method,'replicate':rep,
                       'samples':args.samples,'target':target,'estimate':float(estimates_rep[k]),
                       'exact':float(exact[k]),'elapsed_seconds':elapsed,
                       'effective_sample_size':ess,'rare_event_hits':hit})
            estimates=np.asarray(estimates);err=estimates-exact
            for k,target in enumerate(TARGET_NAMES):
                summ_rows.append({'scenario':scenario,'method':method,'samples_per_replicate':args.samples,
                    'replicates':args.replicates,'target':target,
                    'exact':float(exact[k]),'estimate_mean':float(np.mean(estimates[:,k])),
                    'bias_empirical':float(np.mean(err[:,k])),
                    'rmse_empirical':float(np.sqrt(np.mean(err[:,k]**2))),
                    'relative_rmse_empirical':float(np.sqrt(np.mean(err[:,k]**2))/max(abs(exact[k]),1e-100)),
                    'sample_sd':float(np.std(estimates[:,k],ddof=1)),
                    'mean_seconds':float(np.mean(times)),
                    'mean_effective_sample_size':float(np.mean(esss)),
                    'mean_rare_event_hits':float(np.mean(hits))})
        print(f'{scenario}: exact',*[f'{v:.8g}' for v in exact],
            '| TT ranks',diag['tt_bond_ranks'],'TT params',diag['tt_parameters'],flush=True)
    for name,rows in [('matched_errors.csv',matched_rows),('exact_reference.csv',exact_rows),('replicate_results.csv',raw_rows),
                      ('sampling_summary.csv',summ_rows),('tt_diagnostics.csv',diag_rows)]:
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    metadata={'project':'Sevenky Q-RESILIENCE','version':'0.2',
       'source':'ADB Quantum Approaches to Joint-Loss Modelling for Natural Catastrophe Risk, supplied PDF (7 pages)',
       'sampling_budget_definition':'N independent three-year paths per replicate',
       'methods':methods,'scenario':args.scenario,'samples_per_replicate':args.samples,
       'replicates':args.replicates,'seed':args.seed,'tt_rank':args.tt_rank,
       'python':platform.python_version(),'platform':platform.platform(),
       'numpy':np.__version__,'scipy':__import__('scipy').__version__,
       'notes':['All code is classical CPU code, including TT-SVD; no quantum circuit or quantum hardware.',
                'TT-guided estimator uses exact p/q importance weights; TT compression affects variance, not asymptotic unbiasedness.',
                'Two-country exact model is not evidence of improved scaling to large portfolios.',
                'Rare-event metrics require larger replication budgets for reliable comparative claims.']}
    (out/'environment_and_run.json').write_text(json.dumps(metadata,indent=2))
    return exact_rows,summ_rows,diag_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',type=int,default=8192,help='Three-year paths per replicate, power of 2')
    parser.add_argument('--replicates',type=int,default=12)
    parser.add_argument('--seed',type=int,default=20261121)
    parser.add_argument('--scenario',default='all',choices=['all',*BENCHMARK_EXACT_PRINTED])
    parser.add_argument('--tt-rank',type=int,default=2)
    parser.add_argument('--output',default='results')
    args=parser.parse_args()
    if args.samples<16 or args.samples&(args.samples-1):parser.error('--samples must be power-of-two >=16')
    if args.replicates<2:parser.error('--replicates must be >=2')
    run_all(args)

if __name__=='__main__':main()
