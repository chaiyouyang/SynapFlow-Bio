"""Paired input controls. Freeze original models; refit offline probes per condition."""
from trace_bio055 import fit, trace, POINTS
from probe_bio055 import sample
from eval_bio055 import cases, feed
from bio055_routes import Routes
from bio055 import SEEDS, cortex
import torch, sys, json
from pathlib import Path


def change(rows,kind):
    out=[]
    for p,t in rows:
        if kind=='fixed':p=p[:8]+'zzz'+p[11:]
        elif kind=='short':p=p[:11]+p[p.index('.'):]
        elif kind=='fixed_short':p=p[:8]+'zzz'+p[p.index('.'):]
        out.append((p,t))
    return out


@torch.no_grad()
def run(src,out,seed):
    m=cortex(src,seed,'cuda')
    h=Routes('auto').cuda()
    h.load_state_dict(torch.load(out/str(seed)/'routes.pt',weights_only=True)['heads']['auto'])
    train=sample(); test=cases('same')
    def match(rows):
        _,states=feed(m,[p for p,t in rows])
        _,g=h(torch.cat(states,1),details=True)
        return ((g>=0)==(torch.arange(len(rows),device=g.device)%2)).float().mean().item()
    calibration=match(train[:1024])
    acc=match(test)
    result=dict(calibration=calibration,aligned=acc if calibration>=.5 else 1-acc)
    for kind in ('fixed','short','fixed_short'):
        x,y=trace(m,h,change(train[::2],kind))
        z,t=trace(m,h,change(test[::2],kind))
        result[kind]={p:fit(x[:,i],z[:,i],y,t).tolist() for i,p in enumerate(POINTS)
                      if p in ('y3','period','was_')}
    (out/str(seed)/'controls.json').write_text(json.dumps(result))
    print(seed,result,flush=True)


if __name__=='__main__':
    for seed in SEEDS:run(Path(sys.argv[1]),Path(sys.argv[2]),seed)
