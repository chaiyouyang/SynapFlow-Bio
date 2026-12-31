"""Bio 0.5.4-M. Matched selective recurrence, spatial gradients + local time traces vs TBPTT."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import torch
from torch import nn
from torch.nn import functional as F
from synapflow_bio.bio047.char_codec import EnglishCharCodec047

BATCH,SPAN=50,80
TARGETS=(4000,100000,1000000,10000000)
SEEDS=(541,542,543)
CORPUS=Path('/data/synapflow-bio/corpora')


class Block(nn.Module):
    def __init__(self,width,state,inner):
        super().__init__()
        self.ln=nn.LayerNorm(width)
        self.value=nn.Linear(width,state)
        self.gate=nn.Linear(width,state)
        self.read=nn.Linear(state,width)
        self.mix=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*inner),nn.GLU(),nn.Linear(inner,width))
        with torch.no_grad():
            tau=torch.logspace(0,3,state)
            self.gate.bias.copy_(-torch.log(torch.expm1(1/tau)))

    def forward(self,x,prev,traced):
        u=self.ln(x)
        v=self.value(u)
        keep=torch.sigmoid(self.gate(u))
        h=keep*prev+(1-keep)*v
        y=self.read(h)
        if traced:
            h.retain_grad()
            self.cache=(u.detach(),v.detach(),keep.detach(),prev,h)
        return x+y+self.mix(y),h

    @torch.no_grad()
    def trace(self,old):
        # Autograd already includes the direct term. Add only the decayed past.
        # Cross-layer historical dependencies are omitted, not an exact stacked gradient.
        u,v,r,prev,h=self.cache
        u=F.pad(u,(0,1),value=1.)
        terms=(1-r, r*(1-r)*(prev-v))
        updated=[]
        for i,(p,term) in enumerate(zip((self.value,self.gate),terms)):
            if old is None:
                e=term.unsqueeze(-1)*u.unsqueeze(1)
            else:
                e=old[i]
                e.mul_(r.unsqueeze(-1))
                corr=(e*h.grad.unsqueeze(-1)).sum(0)
                p.weight.grad.add_(corr[:,:-1])
                p.bias.grad.add_(corr[:,-1])
                e.addcmul_(term.unsqueeze(-1),u.unsqueeze(1))
            updated.append(e)
        self.cache=None
        return updated


class Selective(nn.Module):
    def __init__(self,width=256,state=512,inner=104,depth=2):
        super().__init__()
        self.emb=nn.Embedding(101,width)
        self.blocks=nn.ModuleList(Block(width,state,inner) for _ in range(depth))
        self.output=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,101))

    def step(self,ids,states=None,traced=False):
        x=self.emb(ids)
        new=[]
        for i,block in enumerate(self.blocks):
            prev=x.new_zeros(len(x),block.value.out_features) if states is None else states[i]
            x,h=block(x,prev,traced)
            new.append(h)
        return self.output(x),new


def gradients(model,xy,arm):
    model.zero_grad(set_to_none=True)
    states=None
    traces=[None]*len(model.blocks)
    logits=[]
    steps=xy.size(0)-1
    for t in range(steps):
        y,states=model.step(xy[t],states,arm=='D')
        if arm=='D':
            (F.cross_entropy(y,xy[t+1])/steps).backward()
            traces=[b.trace(e) for b,e in zip(model.blocks,traces)]
            states=[s.detach() for s in states]
            y=y.detach()
        logits.append(y)
    logits=torch.stack(logits)
    loss=F.cross_entropy(logits.flatten(0,1),xy[1:].flatten())
    if arm=='E':
        loss.backward()
    elif arm!='D':
        raise ValueError(arm)
    return loss.detach()/math.log(2)


def corpus(codec,split):
    text=(CORPUS/f'alice_{split}.txt').read_text(encoding='utf8')
    clean=' '.join(text.split())
    ids=codec.encode_ids(clean)
    assert len(ids)>10000 and codec.unk_id not in ids
    return torch.tensor(ids),hashlib.sha256(clean.encode()).hexdigest()


def stream(codec,book,seed):
    # Natural English and procedural delayed-copy examples. Never load eval files.
    # Each step has 25 windows per source. Random nonwords exclude the development names.
    rng=random.Random(seed)
    chars='abcdefghijklmnpqrstuvwxyz'
    excluded={'dax','miv','tor','kel','zan','bux','vop','jir'}
    fillers=[' along a narrow path',' inside an empty room',' by a tall stone wall',
             ' through the woods',' below the small hill',' in a peaceful place',
             ' in the early morning',' as the rain continued',' just before dinner']
    def word():
        while True:
            w=''.join(rng.choices(chars,k=3))
            if w not in excluded:
                return w
    def synthetic():
        a,b=word(),word()
        while a==b:
            b=word()
        extra=rng.choice(['',rng.choice(fillers),rng.choice(fillers)+rng.choice(fillers)])
        text=rng.choice([f'Tag {a} was found{extra}. The tag was {a}.',
                         f'Label {a} appeared{extra}. Its label was {a}.',
                         f'{a} met {b}{extra}. The first was {a}.',
                         f'{a} met {b}{extra}. The second was {b}.'])
        return text+' '
    windows=book.unfold(0,SPAN+1,1)
    while True:
        natural=windows[[rng.randrange(len(windows)) for _ in range(BATCH//2)]]
        generated=[]
        for _ in range(BATCH//2):
            line=synthetic()
            while len(line)<SPAN+1:
                line+=synthetic()
            generated.append(codec.encode_ids(line[:SPAN+1]))
        yield torch.cat((natural,torch.tensor(generated))).T.contiguous()


@torch.no_grad()
def validate(model,valid):
    h=None
    pad=(-(len(valid)-1))%SPAN
    inputs=F.pad(valid[:-1],(0,pad)).view(-1,SPAN).T
    targets=F.pad(valid[1:],(0,pad),value=-100).view(-1,SPAN).T
    logits=[]
    for tok in inputs:
        y,h=model.step(tok,h)
        logits.append(y)
    loss=F.cross_entropy(torch.stack(logits).flatten(0,1),targets.flatten())
    return float(loss/math.log(2))


def save(path,data):
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:
        torch.save(data,f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,path)


def log(**fields):
    print(json.dumps(dict(time=time.time(),**fields),allow_nan=False),flush=True)


def train(root,arm,seed):
    dest=root/arm/str(seed)
    dest.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(seed)
    codec=EnglishCharCodec047()
    book,sha=corpus(codec,'train')
    val,val_sha=corpus(codec,'val')
    val=val.cuda()
    model=Selective().cuda()
    params=sum(p.numel() for p in model.parameters())
    assert 980000<=params<=1020000
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=True)
    start=time.monotonic()
    seq=stream(codec,book,seed)
    meta=dict(arm=arm,seed=seed,params=params,train_sha=sha,val_sha=val_sha,
              batch=BATCH,span=SPAN,device=torch.cuda.get_device_name(),targets=TARGETS,
              data='50% Alice train windows, 50% procedural English delayed recall')
    log(**meta)
    total=TARGETS[-1]//(BATCH*SPAN)
    loss_sum=0
    n=0
    for step in range(1,total+1):
        xy=next(seq).cuda()
        lr=.001*min(1.,step/50)*(.1+.9*(1+math.cos(math.pi*step/total))/2)
        opt.param_groups[0]['lr']=lr
        loss=gradients(model,xy,arm)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite loss')
        opt.step()
        count=step*BATCH*SPAN
        loss_sum+=float(loss)
        n+=1
        if count in TARGETS or step%25==0 or step==2:
            metrics=dict(step=step,characters=count,window_bpc=loss_sum/n,lr=lr,
                         elapsed_s=time.monotonic()-start,grad_norm=float(norm),
                         peak_mib=torch.cuda.max_memory_allocated()/2**20)
            if count in TARGETS or step%250==0:
                if shutil.disk_usage(root).free<800*1024**2:
                    raise RuntimeError('disk reserve reached')
                if not all(torch.isfinite(p).all() for p in model.parameters()):
                    raise RuntimeError('invalid checkpoint')
                save(dest/'latest.pt',dict(meta=meta,step=step,model=model.state_dict(),optim=opt.state_dict()))
                if count in TARGETS:
                    save(dest/f'{count}.pt',dict(meta=meta,step=step,model=model.state_dict()))
                    if step==1:
                        restored=torch.load(dest/'latest.pt',map_location='cpu',weights_only=True)
                        assert all(torch.equal(restored['model'][k],v.cpu()) for k,v in model.state_dict().items())
                        metrics['first_batch_sha']=hashlib.sha256(xy.cpu().numpy().tobytes()).hexdigest()
                    else:
                        metrics['val_bpc_80']=validate(model,val)
                metrics['saved']=True
            log(**metrics)
            loss_sum,n=0,0
    log(complete=True,seed=seed,arm=arm)


if __name__=='__main__':
    torch.set_num_threads(1)
    root,arm=sys.argv[1:]
    assert arm in ('D','E')
    for seed in SEEDS:
        train(Path(root),arm,seed)
