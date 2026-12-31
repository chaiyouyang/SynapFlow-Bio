"""Development only. No hippocampal writes or reads; each probe starts cold."""
import json
import sys
import random
import numpy as np
import torch

from bio052_protocol import QUERY, NAMES, TRAIN, VALUES
from synapflow_bio.bio05 import Bio05Config, Bio05CorticoIndexSubstrate


def score(x):
    # shape: role, template, name, neuron
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    x = x / np.maximum(norms, 1e-12)
    cross = (x[:, 0] * x[:, 1]).sum(-1).mean()
    same = (x @ x.swapaxes(-1, -2))[..., ~np.eye(len(NAMES), dtype=bool)].mean()
    return dict(same_entity=float(cross), same_template=float(same),
                index=float(cross-same), silent=int((norms == 0).sum()))


def probe(c):
    c.eval_mode = True
    before = c.syn_w.clone()
    vec = []
    for role in range(2):
        for templates in QUERY:
            for name in NAMES:
                c.reset_dynamics(reset_fast=True)
                prompt = templates[role].format(name)
                end = prompt.index(name) + len(name)
                for i, token in enumerate(c.codec.encode_ids(prompt), 1):
                    seal = c.step_frame_with_wm(token, explore=False, add_noise=False,
                                                allow_fast_write=False, freeze_r_bar_fast=True)
                    if i == end:
                        at_name = seal.ctx_act.clone()
                vec.append(torch.stack([at_name, seal.ctx_act]))
    assert torch.equal(c.syn_w, before)
    z = torch.stack(vec).cpu().numpy().reshape(2, 2, len(NAMES), 2, -1)
    c.eval_mode = False
    return {key: score(z[..., i, :]) for i, key in enumerate(['name_end', 'query_end'])}


def run(seed):
    assert seed in range(201, 206)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    sub = Bio05CorticoIndexSubstrate(Bio05Config(seed=seed, device='cpu'))
    c = sub.cortex
    c.cfg.char_drive_gain = 1.0  # match step_char_frame
    print(json.dumps(dict(seed=seed, stage='initial', **probe(c))), flush=True)
    rng = random.Random(52002)
    stream = [template.format(name, rng.choice(VALUES)) for _ in range(3)
              for template in TRAIN for name in NAMES]
    rng.shuffle(stream)
    steps = 0
    for text in stream:
        c.reset_dynamics(reset_fast=True)
        ids = c.codec.encode_ids(text, add_eos=True)
        for token, target in zip(ids, ids[1:]):
            s = c.step_frame_with_wm(token, explore=False, add_noise=False, allow_fast_write=False)
            c.apply_synapgenesis_update(s, target, update_wm_gate=False)
            steps += 1
    print(json.dumps(dict(seed=seed, stage='trained', steps=steps, **probe(c))), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]))
