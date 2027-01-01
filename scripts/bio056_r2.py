"""R2: change prompt distribution only. S2 weights, optimizer and answer budget match R1."""
from bio056 import Reader, prepare, base, cortex, CODEC, SEEDS, STEPS, batches
import torch, hashlib, sys, random, math
from pathlib import Path
from torch.nn import functional as F

P=['','Yesterday, ','At dawn, ','In town, ']
V=['met','saw','greeted','visited']
Q=['The {} was ','The {} name was ','Who was {}? ','Give the {} name: ']
ROLES=('first','second')
TRAIN=[(i,j,k) for i in range(4) for j in range(4) for k in range(4) if (i+j+k)%4!=3]
COMBO=[(i,j,k) for i in range(4) for j in range(4) for k in range(4) if (i+j+k)%4==3]
ARMS=('multi','noPrefix')


def render(a,b,tail,template,role):
    p,v,q=template
    return f'{p}{a} {v} {b}{tail}. '+q.format(ROLES[role])


def pack(records):
    width=max(len(p)+4 for p,t in records)
    xy=torch.full((len(records),width),-1,dtype=torch.long)
    mask=torch.zeros(len(records),width-1,dtype=torch.bool)
    for i,(p,t) in enumerate(records):
        ids=CODEC.encode_ids(p+t+'.')
        assert CODEC.unk_id not in ids and len(ids)==len(p)+4
        xy[i,:len(ids)]=torch.tensor(ids)
        mask[i,len(p)-1:len(p)+2]=True
    return xy,mask


def change(xy,rng):
    rows={k:[] for k in ARMS}
    for i in range(48,96,4):
        row=xy[i]
        fact=CODEC.decode_ids(row[row>=0].tolist()).split('. The ')[0]
        a,b,tail=fact[:3],fact[8:11],fact[11:]
        assert fact[3:8]==' met '
        u,v,q=rng.choice(TRAIN)
        for k in ARMS:
            temp=(P[u] if k=='multi' else '',V[v],Q[q])
            for x,y in ((a,b),(b,a)):
                for r in (0,1):
                    rows[k].append((render(x,y,tail,temp,r),(x,y)[r]))
    return sum(rows.values(),[])


def train(src,out,seed):
    dest=out/str(seed)
    dest.mkdir(parents=True,exist_ok=False)
    m=cortex(src,seed,'cuda')
    heads={};opts={}
    for k in ARMS:
        torch.manual_seed(seed+56000)
        model=Reader(2).cuda()
        heads[k]=model
        opts[k]=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01,fused=True)
    rng=random.Random(seed+56100)
    digest=hashlib.sha256()
    book,_=base.corpus(CODEC,'train')
    for step,(xy,_) in enumerate(batches(seed,book),1):
        digest.update(xy.numpy().tobytes())
        records=change(xy,rng)
        ids,mask=pack(records)
        args,t=prepare(m,ids.cuda(),mask.cuda())
        scores=[]
        for i,k in enumerate(ARMS):
            sl=slice(i*48,i*48+48)
            opt=opts[k]
            opt.param_groups[0]['lr']=.003*min(step/25,1.)*(.6+.4*math.cos(math.pi*step/STEPS))
            opt.zero_grad(set_to_none=True)
            y=heads[k](*(a[sl] for a in args))
            loss=F.cross_entropy(y.flatten(0,1),t[sl].flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(heads[k].parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step%200==0:scores.append(round(loss.item(),4))
        if scores:print(seed,step,scores,flush=True)
    ref=torch.load(out.parent/'bio056_01'/str(seed)/'heads.pt',weights_only=True,map_location='cpu')
    assert digest.hexdigest()==ref['stream']
    base.save(dest/'heads.pt',dict(seed=seed,stream=digest.hexdigest(),heads={k:h.state_dict() for k,h in heads.items()}))
    print('finished',seed,flush=True)


if __name__=='__main__':
    for seed in map(int,sys.argv[3:]):
        assert seed in SEEDS
        train(Path(sys.argv[1]),Path(sys.argv[2]),seed)
