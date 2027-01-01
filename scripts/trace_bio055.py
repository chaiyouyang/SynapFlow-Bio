"""Post-hoc within-role decoding. Train fresh ridge probes at each landmark."""
from bio055_routes import Routes
from bio055 import CODEC, SEEDS, cortex
from probe_bio055 import sample
from eval_bio055 import cases
from pathlib import Path
import sys, torch, json

POINTS=['x1','x2','x3','space','m','e','t','before_y','y1','y2','y3','period','The_','ordinal','was_','free1','free2']

def trace(m,head,rows):
    parts=[]
    for start in range(0,len(rows),512):
        prompts=[p for p,t in rows[start:start+512]]
        width=max(map(len,prompts))
        ids=torch.tensor([CODEC.encode_ids(p)+[0]*(width-len(p)) for p in prompts],device='cuda')
        indices=torch.tensor([list(range(11))+[p.index('.'),p.index('.')+6,len(p)-6,len(p)-1]
                              for p in prompts],device='cuda')
        states=[]; logits=[]; h=None
        for x in ids.T:
            y,h=m.step(x,h)
            states.append(torch.cat(h,1))
            logits.append(y)
        idx=torch.arange(len(prompts),device='cuda')
        z=torch.stack(states,1)[idx[:,None],indices]
        y=torch.stack(logits,1)[idx,indices[:,-1]]
        h=list(z[:,-1].chunk(2,1))
        free=[]
        for t in range(2):
            x=(y+head(torch.cat(h,1))).argmax(1)
            y,h=m.step(x,h)
            free.append(torch.cat(h,1))
        parts.append(torch.cat([z,torch.stack(free,1)],1))
    return torch.cat(parts),torch.tensor([[ord(c)-97 for c in t] for p,t in rows],device='cuda')


def fit(x,z,y,t):
    a=x.double(); b=z.double()
    u=a.mean(0)
    a=a-u
    lab=torch.nn.functional.one_hot(y,26).flatten(1).double()
    v=lab.mean(0)
    g=a.T@a
    reg=.01*g.diag().mean()
    g.diagonal().add_(reg)
    w=torch.cholesky_solve(a.T@(lab-v),torch.linalg.cholesky(g))
    pred=((b-u)@w+v).view(-1,3,26).argmax(-1)
    ok=pred==t
    return torch.cat([ok,ok.all(1,keepdim=True)],1).double().mean(0)


@torch.no_grad()
def run(src,out,seed):
    m=cortex(src,seed,'cuda')
    head=Routes('auto').cuda()
    head.load_state_dict(torch.load(out/str(seed)/'routes.pt',weights_only=True)['heads']['auto'])
    result={}
    for j in (0,1):
        x,y=trace(m,head,sample()[j::2])
        z,t=trace(m,head,cases('same')[j::2])
        for layer,s in [('both',slice(None)),('lower',slice(None,512)),('upper',slice(512,None))]:
            result[str(j)+layer]={p:fit(x[:,i,s],z[:,i,s],y,t).tolist() for i,p in enumerate(POINTS)}
    (out/str(seed)/'trace.json').write_text(json.dumps(result))
    print(seed,result['0both']['was_'],flush=True)

if __name__=='__main__':
    for seed in SEEDS:run(Path(sys.argv[1]),Path(sys.argv[2]),seed)
