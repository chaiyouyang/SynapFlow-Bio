import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from bio055_routes import Routes, MODES
from bio055 import Head
from control_bio055 import change


def test_budgets():
    for k in MODES:
        assert sum(p.numel() for p in Routes(k).parameters())==52448


def test_shared_equivalence():
    h=Routes('shared')
    torch.nn.init.normal_(h.o.weight)
    old=Head(False)
    old.load_state_dict(h.state_dict())
    x=torch.randn(10,1024)
    torch.testing.assert_close(old(x),h(x))


def test_gate_no_row_index():
    h=Routes('auto')
    torch.nn.init.normal_(h.o.weight)
    x=torch.randn(16,1024)
    idx=torch.randperm(16)
    torch.testing.assert_close(h(x)[idx],h(x[idx],'normal'))
    torch.testing.assert_close(h(x,'normal'),h(x))


def test_selector_gradient():
    h=Routes('auto')
    torch.nn.init.normal_(h.o.weight)
    h(torch.randn(4,1024)).sum().backward()
    assert h.selector.grad.norm()>0


def test_fixed_length():
    row=('dax met tor through the woods. The first was ','dax')
    p,t=change([row],'fixed')[0]
    assert len(p)==len(row[0]) and p[8:11]=='zzz' and t==row[1]
    assert change([row],'short')[0][0]=='dax met tor. The first was '
