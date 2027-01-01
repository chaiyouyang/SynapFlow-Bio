import sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from bio056_r2 import TRAIN,COMBO,P,V,Q,change,pack,CODEC,batches
from eval_bio056_r2 import NEWP,NEWV,NEWQ,suite,surface
from bio055 import held
import torch


def test_disjoint():
    assert all(set(a).isdisjoint(b) for a,b in [(TRAIN,COMBO),(P,NEWP),(V,NEWV),(Q,NEWQ)])
    assert len(set(TRAIN+COMBO))==64
    for j in range(3):
        assert all(sum(t[j]==i for t in TRAIN)==12 for i in range(4))


def test_paired_training():
    xy,_=next(batches(541,torch.arange(1000)))
    rows=change(xy,random.Random(1))
    packed,mask=pack(rows)
    assert len(rows)==96 and mask.sum()==288
    for i,(p,t) in enumerate(rows):
        assert not held(t)
        original=xy[48+i%48]
        assert CODEC.decode_ids(original[original>=0].tolist())[-4:-1]==t
        assert CODEC.decode_ids(packed[i][1:][mask[i]].tolist())==t
        assert surface(p,True)==t


def test_quartets():
    datasets=suite()
    assert len(datasets)==11
    for k,rows in datasets.items():
        assert len(rows)==1536
        for i,(p,t) in enumerate(rows):
            assert held(t)
            assert t==datasets['original'][i][1]
            assert t!=rows[i^1][1] and t==rows[i^3][1]
            if k!='synonym':assert surface(p,True)==t
