import json
import sys
from collections import Counter
from pathlib import Path
from summarize_bio052 import interval
from eval_bio053 import correct,load_cases
from bio053_core import ARMS
from bio053_followup import DATA


def curve(rows):
    return [interval(list(vals)) for vals in zip(*rows)]


def report(root):
    cases={q['id']:q for q in load_cases()}
    pairs={q['id']:q for q in map(json.loads,DATA.read_text().splitlines())}
    paths=[root/str(seed) for seed in range(201,206)]
    checks=[json.loads((p/'checks.json').read_text()) for p in paths]
    report={}
    for arm in [*ARMS,'calibrated','constant']:
        if arm in ARMS:
            data=[json.loads((p/(arm+'.json')).read_text()) for p in paths]
        else:
            data=[r[arm] for r in checks]
        scores=[r['all']['accuracy'] for r in data]
        if arm=='A':
            assert all(r['cpu_equal']==1 for r in data)
            ref=scores
        row=dict(accuracy=curve(scores),index=curve([r['all']['index'] for r in data]),
                 delta=curve([[x-y for x,y in zip(a,b)] for a,b in zip(scores,ref)]),
                 rate=curve([r['rate'] for r in data]),
                 saturated=interval([r['saturated'] for r in data]))
        print(arm,*(round(v['mean']*100,2) for v in row['accuracy']), 'index8',round(row['index'][4]['mean'],3))
        report[arm]=row
        if arm not in ARMS:
            continue
        responses=[]
        for p in paths:
            records=[json.loads(s) for s in (p/(arm+'_english.jsonl')).read_text().splitlines()]
            assert len(records)==48 and {r['id'] for r in records}==cases.keys()
            for r in records:
                assert r['arm']==arm and r['seed']==int(p.name)
                assert r['exact']==correct(r,cases[r['id']]['answer'])
            responses+=records
        row['english']=dict(total=len(responses),exact=sum(r['exact'] for r in responses),
                            stops=Counter(r['stop'] for r in responses),
                            successes=Counter(cases[r['id']]['category'] for r in responses if r['exact']))
        row['switch']=curve([r[arm]['new_over_old'] for r in checks])
        turns=[]
        for p in paths:
            batch=[json.loads(line) for line in (p/(arm+'_two.jsonl')).read_text().splitlines()]
            assert len(batch)==len(pairs)==12 and {r['id'] for r in batch}==pairs.keys()
            for r in batch:
                assert r['arm']==arm and r['seed']==int(p.name)
                assert r['exact']==[correct(r[key],ans) for key,ans in
                                    zip(('first','second'),pairs[r['id']]['answers'])]
            turns.extend(batch)
        row['two_turn']=dict(total=len(turns),first=sum(r['exact'][0] for r in turns),
                             second=sum(r['exact'][1] for r in turns),
                             both=sum(all(r['exact']) for r in turns))
        for control in ('clear','wrong','shuffle'):
            if control in checks[0][arm]:
                row[control]=curve([r[arm][control]['accuracy'] for r in checks])
    (root/'summary.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    report(Path(sys.argv[1]))
