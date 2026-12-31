"""Exploratory paired 2AFC. No labels or held-out responses enter the centering mean."""
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np
from summarize_bio052 import interval


def pair_scores(x, mask):
    # x [8 contexts,8 names,7 delays,neurons]. Retain two names as tests in both contexts.
    scores = []
    for i,j in combinations(range(8),2):
        test = x[:,[i,j]]
        center = np.delete(x,[i,j],axis=1).mean(axis=1,keepdims=True)
        results = []
        for a in (test, test-center):
            norm = np.linalg.norm(a,axis=-1,keepdims=True)
            z = a / np.maximum(norm, 1e-12)
            y = z[np.arange(8)^mask]
            margin = (z*(y-y[:,::-1])).sum(-1)
            results.append((0.5 + 0.5*np.sign(margin)).mean((0,1)))
        scores.append(results)
    return np.mean(scores,axis=0)


def report(root,modes):
    out = {}
    for mode in modes:
        arrays = [np.load(root/str(seed)/(mode+'.npz'))['rates'].astype(float)
                  for seed in range(201,206)]
        for mask,cond in [(1,'suffix'),(7,'all')]:
            a = np.array([pair_scores(x,mask) for x in arrays])
            raw, centered = a[:,0,:], a[:,1,:]
            rec = {}
            for k, block in [('raw',raw),('centered',centered),('paired_delta',centered-raw)]:
                rec[k] = [interval(col.tolist()) for col in block.T]
                print(mode,cond,k,np.round(block.mean(0),3))
            out[mode+'_'+cond]=rec
    (root/'center_check.json').write_text(json.dumps(out,indent=2))


if __name__ == '__main__':
    report(Path(sys.argv[1]),sys.argv[2:])
