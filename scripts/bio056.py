"""0.5.6: controlled response-boundary experiment. Frozen cortex, no temporal gradient."""
import sys, hashlib, math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from bio055 import base, CODEC, cortex, STEPS, SEEDS, batches, features

# Fixed 1:4 subsampling of both layers. All stages use same dimensions.
def norm(x):
    return F.layer_norm(x[...,::4],(256,))


class Reader(nn.Module):
    def __init__(self,stage,decay=False):
        super().__init__()
        self.stage=stage
        self.decay=decay
        self.write=nn.Linear(256,8,bias=False)
        self.write.requires_grad_(stage>=2)
        self.value=nn.Linear(256,48,bias=False)
        self.pack=nn.Linear(384,192)
        self.question=nn.Linear(256,192)
        self.phase=nn.Linear(256,192)
        self.out=nn.Linear(192,101)

    def memory(self,history,lengths,control='normal'):
        x=norm(history)
        age=lengths[:,None]-1-torch.arange(x.size(1),device=x.device)
        # Eight independent bounded write strengths per input. Normalized accumulators.
        gates=(self.write(x)*2).sigmoid()
        if control=='uniform':gates=torch.ones_like(gates)
        weights=gates*(age>=0).unsqueeze(-1)
        if self.stage==0 or self.decay or control=='decay':
            weights=weights*torch.exp(-age.clamp_min(0).float()/4).unsqueeze(-1)
        weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-8)
        slots=weights.transpose(1,2)@self.value(x)
        if control=='erase':slots=torch.zeros_like(slots)
        return self.pack(slots.flatten(1)),weights

    def plan(self,packed,cue):
        return F.layer_norm(packed,(192,))*(1+torch.tanh(self.question(norm(cue))))

    def emit(self,plan,state):
        return self.out(F.silu(plan*(1+torch.tanh(self.phase(norm(state))))))

    def forward(self,history,lengths,live,independent):
        packed,_=self.memory(history,lengths)
        cue=live[:,:1] if self.stage>=3 else live
        return self.emit(self.plan(packed[:,None],cue),independent if self.stage>=4 else live)


@torch.no_grad()
def prepare(m,xy,mask):
    # Mask marks answer loss positions only. Buffer ends at last prompt character.
    n=mask.float().argmax(1)+1
    idx=torch.arange(len(xy),device=xy.device)[:,None]
    pos=n[:,None]+torch.arange(4,device=xy.device)
    targets=xy[idx,pos]
    _,history=features(m,xy[:,:-1])
    live=history[idx,pos-1]
    # Fresh state for decoder. Only previous characters available at each step.
    _,d=features(m,targets[:,:-1])
    return (history,n,live,torch.cat([torch.zeros_like(d[:,:1]),d],1)),targets


def train(src,out,seed,extra=False):
    dest=out/str(seed)
    dest.mkdir(parents=True,exist_ok=extra)
    m=cortex(src,seed,'cuda')
    heads=[];opts=[]
    for k in ([2] if extra else range(5)):
        torch.manual_seed(seed+56000)
        model=Reader(k,decay=extra).cuda()
        heads.append(model)
        opts.append(torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01,fused=True))
    book,_=base.corpus(CODEC,'train')
    digest=hashlib.sha256()
    for step,(xy,mask) in enumerate(batches(seed,book),1):
        digest.update(xy.numpy().tobytes())
        args,t=prepare(m,xy[48:].cuda(),mask[48:].cuda())
        scores=[]
        for head,opt in zip(heads,opts):
            opt.param_groups[0]['lr']=.003*min(step/25,1.)*(.6+.4*math.cos(math.pi*step/STEPS))
            opt.zero_grad(set_to_none=True)
            y=head(*args)
            loss=F.cross_entropy(y.flatten(0,1),t.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step%200==0:scores.append(round(loss.item(),4))
        if scores:print(seed,step,scores,flush=True)
    ck=torch.load(out.parent/'bio055_01'/str(seed)/'heads1000.pt',weights_only=True,map_location='cpu')
    assert digest.hexdigest()==ck['stream']
    base.save(dest/('extra.pt' if extra else 'heads.pt'),dict(seed=seed,stream=digest.hexdigest(),heads=[h.state_dict() for h in heads]))
    print('done',seed,flush=True)


if __name__=='__main__':
    for s in map(int,sys.argv[3:]):
        assert s in SEEDS
        train(Path(sys.argv[1]),Path(sys.argv[2]),s)
