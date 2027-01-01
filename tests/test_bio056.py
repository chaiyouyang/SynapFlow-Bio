import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from bio056 import Reader,base,batches,prepare
from eval_bio056 import encode,decode
from bio055 import CODEC


def test_future_blind():
    m=base.Selective().eval()
    xy,mask=next(batches(541,torch.arange(1000)))
    xy,mask=xy[48:52],mask[48:52]
    n=mask.float().argmax(1)+1
    args,y=prepare(m,xy,mask)
    prompts=[CODEC.decode_ids(row[:k].tolist()) for row,k in zip(xy,n)]
    data=encode(m,prompts)
    for j in range(5):
        h=Reader(j)
        pred=h(*args)
        packed,w=h.memory(args[0],n)
        assert not w[torch.arange(w.shape[1])[None,:]>=n[:,None]].count_nonzero()
        packed2,plan,_=decode(m,h,data,return_state=True)
        torch.testing.assert_close(packed,packed2)
        torch.testing.assert_close(pred[:,0],h.emit(plan,torch.zeros_like(data[2]) if j==4 else data[2]))
        for t in range(4):
            alt=xy.clone()
            alt[torch.arange(len(n)),n+t]=7
            altargs,_=prepare(m,alt,mask)
            torch.testing.assert_close(pred[:,:t+1],h(*altargs)[:,:t+1])


def test_streaming():
    x=torch.randn(5,30,1024)
    n=torch.tensor([3,5,12,15,30])
    for j in range(5):
        h=Reader(j)
        assert h.write.weight.requires_grad==(j>=2)
        from bio056 import norm
        s=torch.zeros(5,8,48)
        mass=torch.zeros(5,8,1)
        for t in range(30):
            z=norm(x[:,t])
            g=(2*h.write(z)).sigmoid().unsqueeze(2)
            d=0.7788007830714049 if j==0 else 1.
            active=(n>t)[:,None,None]
            s=torch.where(active,s*d+g*h.value(z)[:,None],s)
            mass=torch.where(active,mass*d+g,mass)
        torch.testing.assert_close(h.pack((s/mass).flatten(1)),h.memory(x,n)[0])


def test_locked_plan_and_order():
    m=base.Selective().eval()
    ps=['dax met tom. The first was ','tom met dax. The second was ']
    for j in range(5):
        h=Reader(j)
        data=encode(m,ps)
        _,p,q=decode(m,h,data,return_state=True)
        assert torch.equal(p,q)==(j>=3)
        assert decode(m,h,data)==decode(m,h,encode(m,ps[::-1]))[::-1]
