import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import bio055 as b
from eval_bio055 import cases, feed, score


def test_windows():
    xy,mask=next(b.batches(541,torch.arange(1000)))
    assert not mask[:48].any() and mask.sum()==144
    for row,tag in zip(xy[48:],mask[48:]):
        sentence=b.CODEC.decode_ids(row[row>=0].tolist())
        expected=sentence.split()[0 if 'The first' in sentence else 2][:3]
        assert not b.held(expected)
        assert b.CODEC.decode_ids(row[1:][tag].tolist())==expected==sentence[-4:-1]


def test_equal_budget_and_zero():
    z=torch.randn(6,1024)
    for cond in (True,False):
        h=b.Head(cond)
        assert sum(p.numel() for p in h.parameters())==52448
        assert h(z).count_nonzero()==0


def test_pairing():
    rows=cases('same')
    assert all(b.held(t) for p,t in rows)
    assert score(rows,[dict(text=t) for p,t in rows])['quartet']==1
    assert score(rows,[dict(text=rows[i|1][1]) for i in range(len(rows))])['quartet']==0


def test_padding_causal():
    m=b.base.Selective().eval()
    a='abc met def. The first was '
    y,h=feed(m,[a,a+'more'])
    z,t=feed(m,[a])
    for u,v in zip([y]+h,[z]+t):
        torch.testing.assert_close(u[:1],v,atol=1e-5,rtol=1e-4)
