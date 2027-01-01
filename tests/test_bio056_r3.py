import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from task_bio056_r3 import *
from eval_bio056_r3 import trans_decode
from bio056_r2 import pack


def test_params():
    m=Transformer()
    assert abs(count(m)/1004037-1)<.01
    for arm in ['native','shared']:
        h=head_for(541,arm)
        assert abs(count(h)/206437-1)<.01


@torch.no_grad()
def test_future_invariance():
    m=Transformer().eval()
    rows=[('abc met def. The first was ','abc'),('Yesterday, ghi met jkl. Who was second? ','jkl')]
    ids,mask=pack(rows)
    n=mask.float().argmax(1)+1
    for arm in ('shared','native'):
        head=head_for(541,arm)
        args,t=inputs(m,arm,ids,mask)
        y=head(*args)
        assert all(CODEC.decode_ids(a.tolist())==b+'.' for a,(_,b) in zip(t,rows))
        for j in range(4):
            alt=ids.clone()
            alt[torch.arange(len(n)),n+j]=7
            other,_=inputs(m,arm,alt,mask)
            torch.testing.assert_close(y[:,:j+1],head(*other)[:,:j+1])
        ps=[p for p,t in rows]
        out=trans_decode(m,head,ps,arm)
        assert out==trans_decode(m,head,ps[::-1],arm)[::-1]
        assert out[0]==trans_decode(m,head,ps[:1],arm)[0]


def test_readout_gradients():
    m=Transformer().requires_grad_(False)
    xy,mask=pack([('abc met def. The first was ','abc')])
    for arm in ('shared','native'):
        head=head_for(541,arm)
        args,t=inputs(m,arm,xy,mask)
        F.cross_entropy(head(*args).flatten(0,1),t.flatten()).backward()
        assert all(p.grad is None for p in m.parameters())
        assert all(p.grad is not None for p in head.parameters())
