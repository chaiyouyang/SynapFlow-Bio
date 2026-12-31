"""Bio 0.5.2 development protocol. Only the Python standard library is needed."""
from collections import Counter
import json
import random

NAMES = ('dax', 'miv', 'tor', 'kel', 'zan', 'bux', 'vop', 'jir')
VALUES = ('fep', 'wug', 'zot', 'pim', 'nuz', 'bik', 'ral', 'hov')
WRITE = (('{} wears {}.', '{} eats {}.'), ('{} is worn by {}.', '{} is eaten by {}.'))
QUERY = (('Outfit of:{}?', 'Lunch of:{}?'), ('{}: garment?', '{}: meal?'))
TRAIN = ('{} puts on {}.', '{} dines on {}.', 'Clothes for {}?', 'Food for {}?')


def grams(s, n=3):
    return {s[i:i+n] for i in range(len(s)-n+1)}


def scenes(count=256):
    rng = random.Random(52001)
    for _ in range(count):
        name = rng.choice(NAMES)
        vals = rng.sample(VALUES, 2)
        order = rng.sample([0, 1], 2)
        forms = [rng.randrange(2) for _ in order]
        qs = rng.choice(QUERY)
        near = name[0] + 'qq'
        length = rng.randrange(301)
        noise = ((near + ' saw fog. ') * 26)[:length]
        rows = []
        for swap in (0, 1):
            facts = []
            for role, form in zip(order, forms):
                v = vals[role ^ swap]
                args = (v, name) if form else (name, v)
                facts.append(WRITE[form][role].format(*args))
            for r in (0, 1):
                rows.append((facts + [noise], qs[r].format(name), vals[r ^ swap]))
        yield rows


def cache(texts, query, n):
    out = ''
    while len(out) < 4:
        prev = query + out
        for size in ([n] if n else range(min(len(prev), max(map(len, texts))), 0, -1)):
            if size > len(prev):
                continue
            key = prev[-size:]
            hit = next(((s, k) for s in reversed(texts)
                        if (k := s[:-1].rfind(key)) >= 0), None)
            if hit:
                s, k = hit
                out += s[k+size]
                break
        else:
            break
    return out


def baseline(rows):
    results = Counter()
    for texts, q, target in rows:
        for n in range(33):
            results[f'cache{n}' if n else 'backoff'] += cache(texts, q, n) == target + '.'
        words = [s.rstrip('.').split()[-1] for s in texts if s.strip('. ')]
        for i, word in enumerate(words):
            results[f'position{i}'] += word == target
        results['recent'] += words[-1] == target
        for n in (1, 2, 3):
            best = max((s for s in texts if s.strip('. ')), key=lambda s: len(grams(s,n) & grams(q,n)))
            results[f'overlap{n}'] += best.rstrip('.').split()[-1] == target
    return {k: int(v == 4) for k, v in results.items()}


def audit():
    totals = Counter()
    for pair in WRITE:
        for w in pair:
            for qs in QUERY:
                for q in qs:
                    assert not grams(w.lower()) & grams(q.lower())
    groups = list(scenes())
    for rows in groups:
        totals.update(baseline(rows))
    return dict(groups=len(groups), quartet={k: v / len(groups) for k, v in totals.items()},
                strongest=max(totals.values()) / len(groups))


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))

