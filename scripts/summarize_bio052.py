"""Summarize five paired development seeds, using 95% Student intervals (df=4)."""
from pathlib import Path
import json
from statistics import mean, stdev
import sys


def interval(xs):
    m = mean(xs)
    d = 2.776445105 * stdev(xs) / len(xs)**0.5
    return dict(mean=m, lower=m-d, upper=m+d)


def summarize(root):
    rows = {}
    for seed in range(201, 206):
        pair = [json.loads(line) for line in (root/f'{seed}.jsonl').read_text().splitlines()]
        if [(x['seed'], x['stage']) for x in pair] != [(seed,'initial'), (seed,'trained')]:
            raise ValueError(f'Incomplete or unpaired seed {seed}')
        rows[seed] = pair
    out = {}
    for at in ('name_end', 'query_end'):
        a, b = [[v[i][at]['index'] for v in rows.values()] for i in (0, 1)]
        out[at] = dict(initial=interval(a), trained=interval(b),
                       change=interval([y-x for x,y in zip(a,b)]))
    out['positive_query_end'] = out['query_end']['trained']['lower'] > 0
    return out


if __name__ == '__main__':
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
