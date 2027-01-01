"""Bio 0.5.5: readout-only factorial experiment on the frozen 0.5.4-D cortex."""
import hashlib, random, json, math, sys, time, shutil
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import bio054_train as base

CODEC=base.EnglishCharCodec047()
ARMS={'A':(False,1),'B':(False,16),'C':(True,1),'D':(True,16)}
FILL=['',' along a narrow path',' by a tall stone wall',' through the woods',
      ' in the early morning',' in a peaceful place',' inside an empty room',
      ' below the small hill',' just before dinner',' as the rain continued']
STEPS=1000
SEEDS=(541,542,543)
# Reserve by hash, independent of checkpoints and observed output.
def held(w):
    return hashlib.sha256(w.encode()).digest()[0]<32

def pair(rng,test):
    def word():
        while True:
            v=''.join(rng.choices('abcdefghijklmnopqrstuvwxyz',k=3))
            if held(v)==test:
                return v
    a,b=word(),word()
    while b==a:
        b=word()
    return a,b

def quartet(a,b,extra,style='same'):
    assert a!=b
    for x,y in ((a,b),(b,a)):
        for role,ordinal in enumerate(('first','second')):
            fact=f'{x} met {y}{extra}.'
            question=f' The {ordinal} was '
            if style=='fact':fact=f'{x} greeted {y}{extra}.'
            if style=='query':question=f' The {ordinal} name was '
            if style=='balanced':question=f' The {ordinal:6s} was '
            yield fact+question,(x,y)[role]

def batches(seed,book):
    rng=random.Random(seed+55000)
    windows=book.unfold(0,81,1)
    for _ in range(STEPS):
        raw=[]; masks=[]
        for j in range(12):
            a,b=pair(rng,False)
            extra=rng.choice(FILL)
            if j%3==0:extra+=rng.choice(FILL[1:])
            for p,t in quartet(a,b,extra):
                ids=CODEC.encode_ids(p+t+'.')
                assert len(ids)<=81
                raw.append(ids+[-1]*(81-len(ids)))
                mask=[False]*80
                mask[len(p)-1:len(p)+2]=[True]*3
                masks.append(mask)
        natural=windows[[rng.randrange(len(windows)) for _ in range(48)]]
        xy=torch.cat((natural,torch.tensor(raw)),0)
        tag=torch.cat((torch.zeros(48,80,dtype=torch.bool),torch.tensor(masks)),0)
        yield xy,tag


class Head(nn.Module):
    # Both heads use identical trainable tensors. No role, target or time index as input.
    def __init__(self,conditioned,rank=32):
        super().__init__()
        self.conditioned=conditioned
        self.v=nn.Linear(1024,rank)
        self.q=nn.Linear(512,rank)
        self.o=nn.Linear(rank,101,bias=False)
        nn.init.zeros_(self.o.weight)

    def forward(self,h,intervention='normal'):
        v=F.silu(self.v(F.layer_norm(h,(1024,))))
        q=torch.tanh(self.q(F.layer_norm(h[...,512:],(512,))))
        if intervention=='swap':
            # Adjacent test rows ask opposite questions about exactly the same statement.
            q=q.reshape(-1,2,q.size(-1)).flip(1).reshape_as(q)
        elif intervention=='zero':
            q=torch.zeros_like(q)
        elif intervention!='normal':
            raise ValueError(intervention)
        return self.o(v*(1+q) if self.conditioned else v+q)


def objective(logits,targets,mask,weight):
    ce=F.cross_entropy(logits,targets,ignore_index=-1,reduction='none')
    coeff=(1+(weight-1)*mask.float())*(targets>=0)
    return (ce*coeff).sum()/coeff.sum()


def cortex(source,seed,device):
    m=base.Selective()
    ck=source/'D'/str(seed)/'10000000.pt'
    pt=torch.load(ck,map_location='cpu',weights_only=True)
    assert pt['meta']['arm']=='D' and pt['meta']['seed']==seed and pt['step']==2500
    m.load_state_dict(pt['model'])
    return m.to(device).requires_grad_(False).eval()


@torch.no_grad()
def features(m,ids):
    h=None
    yy=[]; hh=[]
    for x in ids.T:
        y,h=m.step(x.clamp_min(0),h)
        yy.append(y)
        hh.append(torch.cat(h,1))
    return torch.stack(yy,1),torch.stack(hh,1)


def train(source,root,seed):
    dest=root/str(seed)
    dest.mkdir(exist_ok=False,parents=True)
    m=cortex(source,seed,'cuda')
    initial={k:v.clone() for k,v in m.state_dict().items()}
    heads={}
    opts={}
    for name,(cond,w) in ARMS.items():
        torch.manual_seed(55000+seed)
        heads[name]=Head(cond).cuda()
        opts[name]=torch.optim.AdamW(heads[name].parameters(),lr=.003,weight_decay=.01,fused=True)
    for key,val in heads['A'].state_dict().items():
        assert all(torch.equal(val,h.state_dict()[key]) for h in heads.values())
    book,sha=base.corpus(CODEC,'train')
    count=0; digest=hashlib.sha256()
    start=time.monotonic()
    for step,(xy,mask) in enumerate(batches(seed,book),1):
        digest.update(xy.numpy().tobytes())
        count+=int((xy[:,1:]>=0).sum())
        xy,mask=xy.cuda(),mask.cuda()
        y,h=features(m,xy[:,:-1])
        h=h.flatten(0,1);y=y.flatten(0,1)
        target=xy[:,1:].flatten()
        mask=mask.flatten()
        lr=.003*min(1,step/25)*(.2+.8*(1+math.cos(math.pi*step/STEPS))/2)
        metrics={}
        for name,(_,w) in ARMS.items():
            head,opt=heads[name],opts[name]
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            logits=y+head(h)
            loss=objective(logits,target,mask,w)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step in (1,100,500,STEPS) or step%200==0:
                metrics[name]=[loss.item(),(logits.detach()[mask].argmax(1)==target[mask]).float().mean().item()]
        if metrics:
            print(json.dumps(dict(seed=seed,step=step,positions=count,seconds=time.monotonic()-start,loss_and_teacher_forced=metrics)),flush=True)
        if step in (100,500,STEPS):
            assert all(torch.equal(v,initial[k]) for k,v in m.state_dict().items())
            base.save(dest/f'heads{step}.pt',dict(seed=seed,step=step,book_sha=sha,stream=digest.hexdigest(),
                     positions=count,params=sum(p.numel() for p in heads['A'].parameters()),
                     heads={k:h.state_dict() for k,h in heads.items()}))
    print('finished',seed,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for seed in map(int,sys.argv[3:]):
        assert seed in SEEDS
        train(Path(sys.argv[1]),Path(sys.argv[2]),seed)
