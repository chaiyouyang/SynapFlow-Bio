"""Paired development results. Intervals reflect model seeds, not unseen prose."""
import csv
import json
import sys
from pathlib import Path
from summarize_bio052 import interval
from bio052_delay import GAPS, compare
import numpy as np


def report(root, modes):
    results = {}
    rows = []
    for mode in modes:
        obs = []
        for seed in range(201,206):
            path = root/str(seed)
            rec = json.loads((path/(mode+'.json')).read_text())
            raw = np.load(path/(mode+'.npz'))['rates']
            assert np.array_equal(raw[0::2,: ,:2],raw[1::2,: ,:2])
            assert rec['full'] == compare(raw.astype(float))
            obs.append(rec)
        results[mode] = obs
        for part in ('full','fast','slow'):
            for cond in ('position','prefix','suffix','all'):
                for metric in ('index','accuracy','margin'):
                    for i,g in enumerate(GAPS):
                        def values(arm):
                            return np.array([v[part][cond][metric][i] for v in results[arm]])
                        x = values(mode)
                        delta = x - values('base')
                        row = dict(mode=mode, region=part, condition=cond, measure=metric, gap=g,
                                   **interval(x.tolist()))
                        row.update({'paired_'+k:v for k,v in interval(delta.tolist()).items()})
                        rows.append(row)
                        if cond=='all' and metric=='accuracy' and part=='full':
                            print(mode, g, 'accuracy %.3f, paired delta %.3f' % (x.mean(),delta.mean()))
    with (root/'summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for mode,obs in results.items():
        drop = [v['full']['all']['accuracy'][0]-v['full']['all']['accuracy'][-1] for v in obs]
        print(mode, '0 minus 32:',interval(drop))


if __name__ == '__main__':
    report(Path(sys.argv[1]),sys.argv[2:])
