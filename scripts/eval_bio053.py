"""Answer-blind generation followed by exact scoring. Standalone English diagnostic."""
import json
import sys
from pathlib import Path
import torch
from bio053_core import Cortex,ARMS
from synapflow_bio.bio047.char_codec import make_pos_tie_rng

DATA=Path(__file__).resolve().parents[1]/'eval'/'english_v1.jsonl'


def load_cases():
    rows = [json.loads(s) for s in DATA.read_text(encoding='utf8').splitlines()]
    assert len(rows)==len({r['id'] for r in rows})==48
    return rows


def prompt(turns):
    return ' '.join('User: '+t for t in turns)+' Assistant: '


def correct(rec,answer):
    if rec['stop']!='eos':
        return False
    text=rec['text'].strip().casefold().removesuffix('.')
    return text==answer.casefold() or (answer=='unknown' and text in {"i don't know","i do not know"})


@torch.no_grad()
def generate(m, arm, prompts, seed, limit=24, silence=False):
    count,first=m.feed(prompts,arm)
    out=[dict(ids=[],text='',stop='cutoff',ties=0) for _ in prompts]
    active=set(range(len(prompts)))
    for step in range(limit):
        next_ids=[m.codec.pad_id]*len(prompts)
        counts=count[m.c.sl_char_out].T.cpu()
        ticks=first.T.cpu()
        if silence:
            counts.zero_()
        for i in sorted(active):
            d=m.codec.decode_from_output_spikes(counts[i],pop_k=m.c.pop_k,
                    first_ticks=ticks[i],tie_rng=make_pos_tie_rng(seed,i,step))
            r=out[i]
            r['ties']+=int(d.is_tie)
            if d.is_zero:
                r['stop']='silent'
            elif d.token_id==m.codec.eos_id:
                r['stop']='eos'
            elif d.token_id<6:
                r['stop']='special'
            else:
                next_ids[i]=d.token_id
                r['ids'].append(d.token_id)
                r['text']+=m.codec.tokens[d.token_id]
                continue
            active.remove(i)
        if not active or step+1==limit:
            break
        count,first=m.frame(torch.tensor(next_ids,device=m.device))
    return out


def main(ck,root,device):
    rows=load_cases()
    prompts=[prompt(r['turns']) for r in rows]
    torch.set_num_threads(1)
    for seed in range(201,206):
        m=Cortex(seed,ck,device)
        for arm in ARMS:
            generated=generate(m,arm,prompts,seed)
            if seed==201:
                assert all(z['stop']=='silent' for z in generate(m,arm,prompts[:2],seed,silence=True))
            file=Path(root)/str(seed)/(arm+'_english.jsonl')
            with file.open('w',encoding='utf8') as f:
                for q,r in zip(rows,generated):
                    f.write(json.dumps(dict(id=q['id'],seed=seed,arm=arm,**r,exact=correct(r,q['answer'])))+'\n')
            print(seed,arm,sum(correct(r,q['answer']) for q,r in zip(rows,generated)),flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
