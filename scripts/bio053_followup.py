"""Two-turn English dialogues. Replay the generated first response, never a gold turn."""
from pathlib import Path
import sys
import json
import torch
from eval_bio053 import prompt,generate,correct,Cortex,ARMS

DATA=Path(__file__).resolve().parents[1]/'eval'/'english_two_turn_v1.jsonl'


def continuation(first,output,second):
    return prompt(first)+' '+output+' '+prompt(second)


def run(ck,root,device):
    torch.set_num_threads(1)
    rows=[json.loads(s) for s in DATA.read_text().splitlines()]
    for seed in range(201,206):
        model=Cortex(seed,ck,device)
        for arm in ARMS:
            first=generate(model,arm,[prompt(r['first']) for r in rows],seed)
            prompts=[continuation(r['first'],a['text'],r['second']) for r,a in zip(rows,first)]
            second=generate(model,arm,prompts,seed+10000)
            with (Path(root)/str(seed)/(arm+'_two.jsonl')).open('w') as f:
                for r,a,b in zip(rows,first,second):
                    flags=[correct(a,r['answers'][0]),correct(b,r['answers'][1])]
                    f.write(json.dumps(dict(seed=seed,arm=arm,id=r['id'],first=a,second=b,exact=flags))+'\n')
        print(seed,flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
