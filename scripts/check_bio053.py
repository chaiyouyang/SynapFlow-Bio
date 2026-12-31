"""Intervention tests on frozen snapshots; never imports the dialogue labels."""
import sys
import json
import random
import torch
from run_bio053 import delay
from bio053_core import ARMS,Cortex,Path
from bio052_protocol import NAMES,TRAIN,VALUES


def switch(m,arm):
    # Compare the new name with the superseded name at the same final position.
    fresh=['Spot '+n for n in NAMES]
    first=[(i,j) for i in range(8) for j in range(8) if i!=j]
    texts=['Find '+NAMES[i]+' now '+NAMES[j] for i,j in first]
    out,_=m.feed(fresh+texts,arm)
    scores=[]
    for step in range(9):
        if step in (0,1,4,8):
            z=torch.nn.functional.normalize(out[m.c.sl_ctx].T,dim=1)
            sims=(z[8:]@z[:8].T).cpu()
            gaps=torch.stack([sims[k,j]-sims[k,i] for k,(i,j) in enumerate(first)])
            scores.append(float((gaps.sign()*.5+.5).mean()))
        if step<8:
            out,_=m.frame(torch.full((64,),m.codec.encode_ids(' near th')[step],device=m.device))
    return scores


def fit_gate(m):
    # Additional calibration arm. Predict next-character surprise from fast spikes
    # with one scalar local delta, no gradient through time or role annotations.
    rng=random.Random(52002)
    stream=[t.format(n,rng.choice(VALUES)) for _ in range(3) for t in TRAIN for n in NAMES]
    rng.shuffle(stream)
    ids=[m.codec.encode_ids(s,add_eos=True) for s in stream]
    m.reset(len(ids),'A')
    feats,errors=[],[]
    for i in range(max(map(len,ids))-1):
        batch=torch.tensor([s[i] if i<len(s) else m.codec.pad_id for s in ids],device=m.device)
        count,_=m.frame(batch)
        pop=count[m.c.sl_char_out][:m.c.n_out_used].T.reshape(len(ids),101,8).sum(-1)
        target=torch.tensor([s[i+1] if i+1<len(s) else -100 for s in ids],device=m.device)
        mask=target>=0
        errors.append(torch.nn.functional.cross_entropy(pop,target,reduction='none')[mask])
        feats.append(count[m.f].T[mask]/12)
    x,y=torch.cat(feats),torch.cat(errors)
    y=(y>y.median()).float()
    w=torch.zeros(x.size(1),device=m.device)
    for _ in range(40):
        w+=2*(x.T@(y-torch.sigmoid(x@w+.5)))/len(y)
    return w[:,None]


@torch.no_grad()
def main(ck,root,device):
    torch.set_num_threads(1)
    for seed in range(201,206):
        m=Cortex(seed,ck,device)
        result={}
        for arm,(_,stp,_) in ARMS.items():
            data={'new_over_old':switch(m,arm)}
            for control in (['clear','wrong']+(['shuffle'] if stp else [])):
                _,r=delay(m,arm,control)
                data[control]=r['all']
                if control=='clear':
                    assert r['all']['accuracy'][1:]==[.125]*6
            result[arm]=data
        w=fit_gate(m)
        for label,weights in [('calibrated',w),('constant',torch.zeros_like(w))]:
            m.calibration=weights
            _,r=delay(m,'D')
            result[label]=r
        (Path(root)/str(seed)/'checks.json').write_text(json.dumps(result))
        print(seed,result['calibrated']['all']['accuracy'],flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
