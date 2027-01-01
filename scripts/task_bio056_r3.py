"""R3 paired task training on frozen neural features, original four positions only."""
from bio056_r3 import Block,Transformer,SEEDS,base,CODEC,count
from bio056_r2 import Reader,change,pack,batches,cortex,prepare
from pathlib import Path
import torch, math, hashlib, sys, time, json, random
from torch import nn
import torch.nn.functional as F

class AttentionReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(256,128),Block(128,365),nn.LayerNorm(128),nn.Linear(128,101))

    def forward(self,last,pos):
        return self.net(last)[torch.arange(len(pos),device=last.device)[:,None],pos]


def adapt(a,b):
    # R1 Reader subsamples ::4. Map every other channel per Transformer layer.
    return torch.cat([a,b],-1).repeat_interleave(2,dim=-1)


def load(src,out,seed,arm):
    if arm=='bio':return cortex(src,seed,'cuda')
    model=Transformer(absolute=arm=='absolute')
    model.load_state_dict(torch.load(out/str(seed)/'transformer.pt',map_location='cpu',weights_only=True)['model'])
    return model.requires_grad_(False).eval().cuda()


def head_for(seed,arm):
    torch.manual_seed(seed+56000)
    return AttentionReader() if arm=='native' else Reader(2)


def inputs(m,arm,xy,mask):
    if arm=='bio':
        args,t=prepare(m,xy,mask)
        return args,t
    n=mask.float().argmax(1)+1
    pos=n[:,None]-1+torch.arange(4,device=n.device)
    a,b=m.hidden(xy[:,:-1].clamp_min(0))
    idx=torch.arange(len(xy),device=n.device)[:,None]
    t=xy[idx,pos+1]
    if arm=='native':return (b,pos),t
    h=adapt(a,b)
    return (h,n,h[idx,pos],None),t


def train(src,out,seed,arm):
    dest=out/str(seed)
    m=load(src,out,seed,arm)
    head=head_for(seed,arm).cuda()
    assert abs(count(head)/206437-1)<.01 and not any(p.requires_grad for p in m.parameters())
    opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.01,fused=True)
    book,_=base.corpus(CODEC,'train')
    rng=random.Random(seed+56100)
    orig=hashlib.sha256()
    digest=hashlib.sha256()
    positions=0; padded=0; sq=0
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for step,(xy,_) in enumerate(batches(seed,book),1):
        orig.update(xy.numpy().tobytes())
        ids,mask=pack(change(xy,rng))
        ids,mask=ids[:48],mask[:48]
        digest.update(ids.numpy().tobytes())
        digest.update(mask.numpy().tobytes())
        positions+=int((ids[:,1:]>=0).sum())
        padded+=48*(ids.size(1)-1)
        sq+=48*(ids.size(1)-1)**2
        args,t=inputs(m,arm,ids.cuda(),mask.cuda())
        opt.param_groups[0]['lr']=.003*min(step/25,1.)*(.6+.4*math.cos(math.pi*step/1000))
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(head(*args).flatten(0,1),t.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%250==0:print(seed,arm,step,loss.item(),flush=True)
    torch.cuda.synchronize()
    report=dict(arm=arm,device=torch.cuda.get_device_name(),seconds=time.monotonic()-start,
                mib=torch.cuda.max_memory_allocated()/2**20,stream=digest.hexdigest(),positions=positions,
                padded=padded,sq=sq,params=count(head),total=count(m)+count(head),seed=seed)
    ref=torch.load(src.parent/'bio056_r2'/str(seed)/'heads.pt',map_location='cpu',weights_only=True)
    assert orig.hexdigest()==ref['stream']
    if arm=='bio':
        report['max_weight_diff']=max(float((v.cpu()-ref['heads']['multi'][k]).abs().max()) for k,v in head.state_dict().items())
    base.save(dest/(arm+'.pt'),head.state_dict())
    (dest/(arm+'.json')).write_text(json.dumps(report))
    print(report,flush=True)


if __name__=='__main__':
    src,out=map(Path,sys.argv[1:3])
    for seed in SEEDS:
        for arm in sys.argv[3:]:train(src,out,seed,arm)
