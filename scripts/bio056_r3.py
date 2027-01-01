"""R3: matched causal Transformer. No tuning on test data."""
import sys, time, json, hashlib, math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from bio056 import base, CODEC, SEEDS

def count(m):
    return sum(p.numel() for p in m.parameters())

class Block(nn.Module):
    def __init__(self,d=256,ff=412):
        super().__init__()
        self.a=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,ff),nn.GELU(),nn.Linear(ff,d))
        freq=10000**(-torch.arange(0,64,2)/64)
        angles=torch.arange(256)[:,None]*freq
        self.register_buffer('cos',angles.cos(),persistent=False)
        self.register_buffer('sin',angles.sin(),persistent=False)

    def rotate(self,x):
        if getattr(self,'absolute',False):return x
        c,s=self.cos[:x.size(2)],self.sin[:x.size(2)]
        u,v=x[...,::2],x[...,1::2]
        return torch.stack([u*c-v*s,u*s+v*c],-1).flatten(-2)

    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.a(x)).view(b,t,3,d//64,64).permute(2,0,3,1,4).unbind()
        a=F.scaled_dot_product_attention(self.rotate(q),self.rotate(k),v,is_causal=True)
        x=x+self.out(a.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)

class Transformer(nn.Module):
    def __init__(self,absolute=False):
        super().__init__()
        self.emb=nn.Embedding(101,256)
        self.one=Block()
        self.two=Block()
        self.out=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,101))
        self.one.absolute=self.two.absolute=absolute
        if absolute:
            a=torch.arange(256)[:,None]*10000**(-torch.arange(0,256,2)/256)
            self.register_buffer('pos',torch.stack([a.sin(),a.cos()],-1).flatten(1),persistent=False)

    def hidden(self,ids):
        x=self.emb(ids)
        if self.one.absolute:x=x+self.pos[:ids.size(1)]
        a=self.one(x)
        return a,self.two(a)

    def forward(self,ids):
        return self.out(self.hidden(ids)[1])


@torch.no_grad()
def bpc(m,data):
    pad=(-(len(data)-1))%80
    x=F.pad(data[:-1],(0,pad)).view(-1,80)
    t=F.pad(data[1:],(0,pad),value=-100)
    return float(F.cross_entropy(m(x).flatten(0,1),t)/math.log(2))


def train(src,out,seed,absolute=False):
    dest=out/str(seed)
    dest.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(seed)
    book,sha=base.corpus(CODEC,'train')
    valid,vsha=base.corpus(CODEC,'val')
    valid=valid.cuda()
    m=Transformer(absolute).cuda()
    log=[json.loads(s) for s in (src/'D.log').read_text().splitlines() if s.startswith('{')]
    i=next(i for i,r in enumerate(log) if r.get('seed')==seed and 'train_sha' in r)
    ref=log[i]
    assert ref['train_sha']==sha and ref['val_sha']==vsha
    assert ref['device']==torch.cuda.get_device_name() and base.SPAN==80 and base.BATCH==50
    assert abs(count(m)/ref['params']-1)<.01
    seq=base.stream(CODEC,book,seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01,fused=True)
    torch.cuda.reset_peak_memory_stats()
    digest=hashlib.sha256()
    start=time.monotonic()
    for step in range(1,2501):
        xy=next(seq)
        digest.update(xy.numpy().tobytes())
        if step==1:assert digest.hexdigest()==log[i+1]['first_batch_sha']
        xy=xy.cuda()
        opt.param_groups[0]['lr']=.001*min(1.,step/50)*(.1+.9*(1+math.cos(math.pi*step/2500))/2)
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(xy[:-1].T).flatten(0,1),xy[1:].T.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%500==0 or step==1: print(seed,step,loss.item()/math.log(2),flush=True)
        if 4000*step in base.TARGETS and step!=1:val=bpc(m,valid)
        if step%250==0 or 4000*step in base.TARGETS:
            base.save(dest/'latest.pt',dict(step=step,model=m.state_dict(),optim=opt.state_dict()))
    torch.cuda.synchronize()
    stats=dict(params=count(m),seed=seed,stream=digest.hexdigest(),val=val,device=ref['device'],
               seconds=time.monotonic()-start,mib=torch.cuda.max_memory_allocated()/2**20)
    stats['held']=bpc(m,base.corpus(CODEC,'heldout')[0].cuda())
    base.save(dest/'transformer.pt',dict(model=m.state_dict(),stats=stats))
    (dest/'base.json').write_text(json.dumps(stats))
    print(stats,flush=True)

if __name__=='__main__':
    for seed in SEEDS:train(Path(sys.argv[1]),Path(sys.argv[2]),seed)
