"""Paired cortex diagnostics. No hippocampal access, no generated text."""
from pathlib import Path
import random
import sys
import json
import numpy as np
import torch
from bio052_protocol import NAMES, TRAIN, VALUES
from synapflow_bio.bio05 import Bio05Config, Bio05CorticoIndexSubstrate

GAPS = (0,1,2,4,8,16,32)
PREFIX = ('Find ', 'Spot ')
LEAD = ('', 'Now ')
TAIL = (' near the old bridge by the lake.', ' past the red barn on the hillside.')
CONDITIONS = [(p,t,s) for p in range(2) for t in range(2) for s in range(2)]


def fit(c):
    rng = random.Random(52002)
    stream = [template.format(name, rng.choice(VALUES)) for _ in range(3)
              for template in TRAIN for name in NAMES]
    rng.shuffle(stream)
    for text in stream:
        c.reset_dynamics(reset_fast=True)
        ids = c.codec.encode_ids(text, add_eos=True)
        for token, target in zip(ids, ids[1:]):
            seal = c.step_frame_with_wm(token, explore=False, add_noise=False, allow_fast_write=False)
            c.apply_synapgenesis_update(seal, target, update_wm_gate=False)


def compare(x):
    # x: conditions x names x gaps x neurons. Each comparison uses distinct contexts.
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    z = x / np.maximum(norm, 1e-12)
    z = z.transpose(0,2,1,3)
    n = len(NAMES)
    off = ~np.eye(n, dtype=bool)
    within = (z @ z.swapaxes(-1,-2))[:,:,off].mean((0,2))
    out = dict(silent=(norm[...,0]==0).sum((0,1)).tolist(),
               rate=x.mean((0,1,3)).tolist(), within=within.tolist())
    for label, mask in [('position',4), ('prefix',2), ('suffix',1), ('all',7)]:
        y = z[np.arange(8)^mask]
        sim = z @ y.swapaxes(-1,-2)
        good = sim.diagonal(axis1=-2,axis2=-1)
        ties = sim == sim.max(-1,keepdims=True)
        win = ties.diagonal(axis1=-2,axis2=-1) / ties.sum(-1)
        out[label] = dict(index=(good.mean((0,2))-within).tolist(),
                          accuracy=win.mean((0,2)).tolist(),
                          margin=(good.mean((0,2))-sim[:,:,off].mean((0,2))).tolist())
    return out


def probe(c, root, mode):
    c.eval_mode = True
    base = c.syn_w.clone()
    data = []
    for p,t,s in CONDITIONS:
        rows = []
        for name in NAMES:
            c.reset_dynamics(reset_fast=True)
            prefix = LEAD[p]+PREFIX[t]+name
            vec = []
            for i, token in enumerate(c.codec.encode_ids(prefix+TAIL[s][:32]),1):
                seal = c.step_frame_with_wm(token, explore=False, add_noise=False,
                                            allow_fast_write=False, freeze_r_bar_fast=True)
                if i-len(prefix) in GAPS:
                    vec.append(seal.ctx_act.numpy().copy())
            rows.append(vec)
        data.append(rows)
        print(mode, p,t,s, flush=True)
    assert torch.equal(c.syn_w, base)
    data = np.asarray(data)
    assert data.shape == (8,8,7,1028) and np.isfinite(data).all()
    np.savez_compressed(root/(mode+'.npz'), rates=data)
    results = {part: compare(data[..., sl].astype(float)) for part,sl in
               [('full',slice(None)),('fast',slice(0,514)),('slow',slice(514,None))]}
    (root/(mode+'.json')).write_text(json.dumps(results, indent=2))


def run(root, seed, mode):
    assert seed in range(201,206)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    c = Bio05CorticoIndexSubstrate(Bio05Config(seed=seed,device='cpu')).cortex
    c.cfg.char_drive_gain = 1.
    root = root/str(seed)
    root.mkdir(exist_ok=True)
    path = root/'complete.pt'
    if mode in ('base', 'verify'):
        fit(c)
        if mode == 'verify':
            for k,v in torch.load(root/'trained.pt',weights_only=True).items():
                assert torch.equal(v, getattr(c,k)), k
        torch.save({k:getattr(c,k).clone() for k in ('syn_w','theta','r_bar','beta','b_bias')},path)
        print('fitted', seed, flush=True)
        if mode == 'verify':
            return
    else:
        for k,v in torch.load(path,weights_only=True).items():
            getattr(c,k).copy_(v)
        if mode == 'long':
            c.beta[c.sl_ctx_slow].pow_(0.25)
        elif mode == 'short':
            c.beta[c.sl_ctx_slow].pow_(4.)
        elif mode != 'reload':
            raise ValueError(mode)
    probe(c,root,mode)


if __name__ == '__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
