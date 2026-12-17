"""How finely can the situations be told apart with the data we have? Repeated 5-fold cross-validation by
match: values are estimated on 4/5 of the matches, the greedy choice is scored on the rest."""
import collections
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'controllers', 'participant'))
from strategist import NAMES  # noqa: E402

rows = [json.loads(line) for line in open(sys.argv[1], encoding='utf-8')]
matches = sorted({r['match'] for r in rows})


def feats(text):
    p = [q.strip() for q in text.replace('Karar:', '').split('.') if q.strip()]
    o = p[0].split(', ')
    dist = o[1] if len(o) == 3 else o[0]
    return {'opp': p[0], 'dist': dist, 'border': p[1], 'falls': p[2], 'seen': p[3], 'own': p[4]}


for r in rows:
    r['f'] = feats(r['text'])
HIER = {
    'overall': [()], 'dist': [(), ('dist',)], 'falls': [(), ('falls',)], 'seen': [(), ('seen',)], 'own': [(), ('own',)],
    'border': [(), ('border',)],
    'dist+falls': [(), ('dist',), ('dist', 'falls')], 'falls+seen': [(), ('falls',), ('falls', 'seen')],
    'dist+seen': [(), ('dist',), ('dist', 'seen')], 'dist+own': [(), ('dist',), ('dist', 'own')],
    'all': [(), ('opp',), ('opp', 'falls'), ('opp', 'border', 'falls', 'seen', 'own')],
}
print('rows per strategy', collections.Counter(r['strategy'] for r in rows))
for name, hier in HIER.items():
    for strength in (6, 30):
        scores = []
        for rep in range(20):
            rng = random.Random(rep)
            ms = matches[:]
            rng.shuffle(ms)
            got, seen_n = 0.0, 0
            for k in range(5):
                test = set(ms[k::5])
                base, sums = collections.defaultdict(list), collections.defaultdict(lambda: [0.0, 0.0])
                for r in rows:
                    if r['match'] not in test:
                        base[r['opp'], r['side']].append(r['reward'])
                base = {q: np.mean(v) for q, v in base.items()}
                for r in rows:
                    if r['match'] not in test:
                        for h in hier:
                            s = sums[tuple(r['f'][x] for x in h), r['strategy']]
                            s[0] += r['reward'] - base[r['opp'], r['side']]
                            s[1] += 1
                for r in rows:
                    if r['match'] in test:
                        vals = []
                        for n in NAMES:
                            v = 0.0
                            for h in hier:
                                s = sums.get((tuple(r['f'][x] for x in h), n), (0.0, 0.0))
                                v = (s[0] + strength * v) / (s[1] + strength)
                            vals.append(v)
                        if NAMES[int(np.argmax(vals))] == r['strategy']:
                            got += r['reward'] - base[r['opp'], r['side']]
                            seen_n += 1
            scores.append(got / max(seen_n, 1))
        print(f'{name:12s} strength {strength:2d}: {np.mean(scores):+.3f} +- {np.std(scores):.3f}')
base = collections.defaultdict(list)
for r in rows:
    base[r['opp'], r['side']].append(r['reward'])
for key in ('dist', 'falls', 'seen', 'own', 'border'):
    cells = collections.defaultdict(list)
    for r in rows:
        cells[r['f'][key], r['strategy']].append(r['reward'] - np.mean(base[r['opp'], r['side']]))
    for v in sorted({c[0] for c in cells}):
        print(f'{key:7s} {v:18s}' + ''.join(f'  {n} {np.mean(cells[v, n]):+.2f} ({len(cells[v, n])})' if cells[v, n] else f'  {n} -' for n in NAMES))
