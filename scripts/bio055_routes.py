"""Round 2. Paired two-path residuals on identical frozen D features."""
from pathlib import Path
import sys, math, hashlib
import torch
from torch import nn
import torch.nn.functional as F
from bio055 import CODEC, base, cortex, features, objective, batches, STEPS, SEEDS, Head

MODES=('shared','auto','random','oracle','aux')

class Routes(Head):
    def __init__(self,mode):
        super().__init__(False)
        self.mode=mode
        if mode in ('auto','aux'):
            # Exchange the 32 q biases for 32 selector weights.
            self.q.register_parameter('bias',None)
            self.selector=nn.Parameter(torch.randn(32)*.05)

    def forward(self,h,route=None,details=False):
        if isinstance(route,str):
            if route!='normal':raise ValueError(route)
            route=None
        v=F.silu(self.v(F.layer_norm(h,(1024,))))
        q=torch.tanh(self.q(F.layer_norm(h[...,512:],(512,))))
        g=None
        if route is None:
            if self.mode in ('auto','aux'):
                g=q@self.selector
                route=g.sigmoid()
            elif self.mode=='shared':
                route=q.new_full(q.shape[:-1],.5)
            else:
                raise ValueError('control requires explicit routing')
        mix=torch.stack([1-route,route],-1).unsqueeze(-1)
        out=self.o(((v+q).unflatten(-1,(2,16))*mix*2).flatten(-2))
        return (out,g) if details else out


def train(src,out,seed):
    dest=out/str(seed)
    dest.mkdir(parents=True,exist_ok=False)
    m=cortex(src,seed,'cuda')
    initial={k:v.clone() for k,v in m.state_dict().items()}
    heads={}; optim={}
    for k in MODES:
        torch.manual_seed(55000+seed)
        heads[k]=Routes(k).cuda()
        assert sum(p.numel() for p in heads[k].parameters())==52448
        optim[k]=torch.optim.AdamW(heads[k].parameters(),lr=.003,weight_decay=.01,fused=True)
    gen=torch.Generator(device='cuda').manual_seed(95500+seed)
    book,sha=base.corpus(CODEC,'train')
    digest=hashlib.sha256()
    for step,(xy,mask) in enumerate(batches(seed,book),1):
        digest.update(xy.numpy().tobytes())
        xy,mask=xy.cuda(),mask.cuda()
        y,h=features(m,xy[:,:-1])
        y,h=y.flatten(0,1),h.flatten(0,1)
        role=(torch.arange(len(xy),device='cuda')%2).float()[:,None].expand_as(mask).flatten()
        mask=mask.flatten()
        forced=torch.where(mask,role,.5)
        noise=torch.where(mask,torch.randint(2,role.shape,device='cuda',generator=gen).float(),.5)
        target=xy[:,1:].flatten()
        stats={}
        for k,head in heads.items():
            opt=optim[k]
            opt.param_groups[0]['lr']=.003*min(1,step/25)*(.2+.8*(1+math.cos(math.pi*step/STEPS))/2)
            opt.zero_grad(set_to_none=True)
            delta,g=head(h,{'random':noise,'oracle':forced}.get(k),True)
            loss=objective(y+delta,target,mask,16)
            if k=='aux':
                # Training-only role supervision. Test selector sees only h.
                loss=loss+.1*(F.binary_cross_entropy_with_logits(g,role,reduction='none')*mask).sum()/mask.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step%200==0:stats[k]=round(loss.item(),5)
        if stats:print(seed,step,stats,flush=True)
    ref=torch.load(out.parent/'bio055_01'/str(seed)/'heads1000.pt',map_location='cpu',weights_only=True)
    assert ref['stream']==digest.hexdigest()
    assert all(torch.equal(v,initial[k]) for k,v in m.state_dict().items())
    base.save(dest/'routes.pt',dict(seed=seed,book_sha=sha,stream=digest.hexdigest(),
               heads={k:h.state_dict() for k,h in heads.items()}))
    print('finished',seed,flush=True)

if __name__=='__main__':
    for seed in map(int,sys.argv[3:]):
        assert seed in SEEDS
        train(Path(sys.argv[1]),Path(sys.argv[2]),seed)
