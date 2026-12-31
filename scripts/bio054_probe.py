"""Fixed held-template ridge audit on Bio052 cortical checkpoints, no network updates."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import torch
from bio053_core import Cortex
from bio052_delay import NAMES,GAPS,LEAD,PREFIX,TAIL,CONDITIONS,compare
from summarize_bio052 import interval

TRAIN_P = ('Meet ','Call ','Tell ','Show ','Read ','Look up ','Remember ','Ask ')
TRAIN_S = (' beside a quiet road in the city.',' with a small basket on the table.',
           ' before the clock strikes midnight.',' behind the front door of the room.')
TEST_P = tuple(l+p for l in LEAD for p in PREFIX)
REGIONS = ['rate','voltage','adaptation','delay','joint']


@torch.no_grad()
def extract(m,prefixes,tails):
    cases=[(p,n,s) for p in prefixes for s in tails for n in NAMES]
    count,_=m.feed([p+n for p,n,s in cases],'A')
    ids=torch.tensor([m.codec.encode_ids(s[:32]) for _,_,s in cases],device=m.device).T
    assert ids.shape[0]==32
    sl=m.c.sl_ctx
    features=[]
    for i in range(33):
        if i in GAPS:
            features.append([v.T.cpu().numpy().copy() for v in
                (count[sl]/12,m.v[sl],m.ahp[sl],torch.cat([h[sl] for h in m.hist]))])
        if i<32:
            count,_=m.frame(ids[i])
    return features


def ridge(x,z,perm):
    # Center and scale using training examples alone. Linear ridge, dual solution.
    tr,te=[],[]
    for a,b in zip(x,z):
        avg=a.mean(0)
        norm=np.sqrt(np.mean(np.sum((a-avg)**2,axis=1))).clip(1e-9)
        tr.append((a-avg)/norm)
        te.append((b-avg)/norm)
    a=np.concatenate(tr,1).astype('float64')
    b=np.concatenate(te,1).astype('float64')
    y=np.eye(8)[np.arange(len(a))%8]
    weights=np.linalg.solve(a@a.T+0.1*len(tr)*np.eye(len(a)),np.column_stack([y,y[perm]]))
    scores=b@a.T@weights
    def acc(v):
        tied=v==v.max(1,keepdims=True)
        return float(np.mean(tied[np.arange(len(b)),np.arange(len(b))%8]/tied.sum(1)))
    return [acc(v) for v in np.split(scores,2,axis=1)],scores[:,:8]


def main(ck,root):
    torch.set_num_threads(1)
    root=Path(root)
    root.mkdir(exist_ok=True,parents=True)
    assert set(TRAIN_P).isdisjoint(TEST_P) and set(TRAIN_S).isdisjoint(TAIL)
    results=[]
    for seed in range(201,206):
        m=Cortex(seed,ck,'cuda:0')
        train=extract(m,TRAIN_P,TRAIN_S)
        test=extract(m,TEST_P,TAIL)
        shared=extract(m,TRAIN_P,TAIL)
        base=np.load(Path(ck)/str(seed)/'base.npz')['rates']
        assert np.array_equal(np.stack([x[0] for x in test],1).reshape(base.shape),base)
        rec={}
        raw={}
        for label,fit in [('held',train),('shared_tail',shared)]:
            rng=np.random.default_rng(5400+seed)
            perm=rng.permutation(len(fit[0][0]))
            for i,g in enumerate(GAPS):
                for j,k in enumerate(REGIONS):
                    sl=slice(j,j+1) if j<4 else slice(None)
                    v,scores=ridge(fit[i][sl],test[i][sl],perm)
                    name=f'{label}_{k}_{g}'
                    rec[name]=v
                    raw[name]=scores
        np.savez_compressed(root/f'scores{seed}.npz',**raw)
        (root/f'{seed}.json').write_text(json.dumps(rec))
        print(seed,rec['held_joint_8'],flush=True)
        results.append(rec)
    agg={key:[interval([r[key][i] for r in results]) for i in (0,1)] for key in rec}
    (root/'summary.json').write_text(json.dumps(agg,indent=2))
    for s in ('held','shared_tail'):
        for k in REGIONS:
            print(s,k,[round(agg[f'{s}_{k}_{g}'][0]['mean'],3) for g in GAPS])
    print(agg['held_joint_8'])


if __name__=='__main__':
    main(*sys.argv[1:])
