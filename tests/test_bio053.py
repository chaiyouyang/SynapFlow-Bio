from pathlib import Path
import sys
import json
from collections import Counter
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from bio053_core import Cortex,ARMS,Bio05Config,Bio05CorticoIndexSubstrate
from bio053_english import build
from bio053_followup import continuation,DATA
from eval_bio053 import load_cases,prompt,correct,generate


def test_disjoint_dialogue_scoring():
    cases=load_cases()
    assert cases==build()
    assert set(Counter(q['category'] for q in cases).values())=={8}
    assert all(prompt(q['turns']).isascii() and q['turns'][-1].endswith('?') for q in cases)
    assert correct(dict(stop='eos',text='JUNE.'),'June')
    assert correct(dict(stop='eos',text="I don't know."),'unknown')
    for stop in ['silent','cutoff','special']:
        assert not correct(dict(stop=stop,text='June'),'June')
    rows=[json.loads(s) for s in DATA.read_text().splitlines()]
    assert len({r['id'] for r in rows})==12
    for r in rows:
        assert continuation(r['first'],'xxx',r['second']).count('xxx')==1


@pytest.fixture(scope='module')
def model(tmp_path_factory):
    prev=torch.get_num_threads()
    torch.set_num_threads(1)
    path=tmp_path_factory.mktemp('bio053')/'201'
    path.mkdir()
    c=Bio05CorticoIndexSubstrate(Bio05Config(seed=201,device='cpu')).cortex
    torch.save({k:getattr(c,k) for k in ('syn_w','theta','r_bar','b_bias','beta')},path/'complete.pt')
    yield Cortex(201,path.parent,'cpu')
    torch.set_num_threads(prev)


def test_native_frame_and_no_padding_influence(model):
    c=model.c
    c.cfg.char_drive_gain=1.
    c.eval_mode=True
    c.reset_dynamics(reset_fast=True)
    for token in c.codec.encode_ids('Find dax'):
        s=c.step_frame_with_wm(token,explore=False,add_noise=False,allow_fast_write=False,freeze_r_bar_fast=True)
    counts,first=model.feed(['Find dax','A longer item.'],'A')
    assert torch.equal(counts[c.sl_ctx,0]/12,s.ctx_act)
    assert torch.equal(counts[c.sl_char_out,0],s.out_counts)
    assert torch.equal(first[:,0],s.first_ticks)


def test_bounded_state_and_reset(model):
    assert len(ARMS)==7
    model.feed(['Find dax'],'G')
    assert model.u.max()>0 and model.x.min()<1
    for v in (model.u, model.x, *model.gates):
        assert (v>=0).all() and (v<=1).all()
    model.reset(1,'G')
    assert not model.v.any() and not model.u.any() and model.x.eq(1).all()
    assert all(not v.any() for v in model.hist)
    assert generate(model,'G',['Who?'],201,silence=True)[0]['stop']=='silent'
