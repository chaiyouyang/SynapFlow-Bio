"""Diagnostic only. Fit all three letters jointly at answer onset, without decoding feedback."""
import sys, random, json
from pathlib import Path
import torch
from bio055 import pair, quartet, FILL, cortex, SEEDS
from eval_bio055 import cases, feed


def sample():
    rng=random.Random(75551)
    rows=[]
    for i in range(2048):
        a,b=pair(rng,False)
        extra=rng.choice(FILL)
        if i%3==0:extra+=rng.choice(FILL[1:])
        rows.extend(quartet(a,b,extra))
    return rows


def data(m,rows):
    x=torch.cat([torch.cat(feed(m,[p for p,t in rows[i:i+512]])[1],1)
                 for i in range(0,len(rows),512)]).double()
    y=torch.tensor([[ord(c)-97 for c in t] for p,t in rows],device=x.device)
    return x,y


@torch.no_grad()
def run(source,out,seed):
    m=cortex(source,seed,'cuda')
    x,y=data(m,sample())
    z,t=data(m,cases('same'))
    result={}
    for mode in ['pooled','role_oracle','shuffled']:
        pred=torch.empty_like(t)
        for s in ([slice(None)] if mode=='pooled' else [slice(j,None,2) for j in range(2)]):
            a=x[s]; b=z[s]
            u=a.mean(0)
            a=a-u
            b=b-u
            lab=torch.nn.functional.one_hot(y[s],26).flatten(1).double()
            if mode=='shuffled':
                lab=lab[torch.randperm(len(lab),generator=torch.Generator().manual_seed(seed))]
            v=lab.mean(0)
            g=a.T@a
            reg=.01*g.diag().mean()
            w=torch.linalg.solve(g+reg*torch.eye(len(g),device=g.device),a.T@(lab-v))
            pred[s]=(b@w+v).view(-1,3,26).argmax(-1)
        result[mode]=[]
        for j in range(2):
            ok=pred[j::2]==t[j::2]
            result[mode].append(ok.double().mean(0).tolist()+[ok.all(1).double().mean().item()])
    print(seed,result)
    (out/str(seed)/'probe.json').write_text(json.dumps(result))


if __name__=='__main__':
    for seed in SEEDS:run(Path(sys.argv[1]),Path(sys.argv[2]),seed)
