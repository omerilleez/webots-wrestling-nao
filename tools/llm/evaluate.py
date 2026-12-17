"""Compare who decides the strategy, on start positions never used for training.

    python tools/llm/evaluate.py --modes llm saldir random --reps 2 --duration 60
"""

import argparse
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collect  # noqa: E402

FIRST_REP = 1000  # training uses small seeds

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--modes', nargs='+', default=['llm', 'saldir', 'random'])
    ap.add_argument('--opponents', nargs='+', default=collect.batch.DEFAULT_OPPONENTS)
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--duration', type=float, default=60)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(collect.RESULTS, 'evaluation.jsonl'))
    a = ap.parse_args()
    games = []
    for rep in range(FIRST_REP, FIRST_REP + a.reps):
        for opp in a.opponents:
            for side in ('red', 'blue'):
                for mode in a.modes:
                    m = f'random:eval{opp}{side}{rep}' if mode == 'random' else mode
                    games.append((f'ev_{mode}', opp, side, rep, m, a.duration))
    stats = collections.defaultdict(list)
    chosen = collections.defaultdict(collections.Counter)
    with ThreadPoolExecutor(a.jobs) as ex, open(a.out, 'w', encoding='utf-8') as f:
        for summary, decisions in ex.map(lambda g: collect.play(*g), games):
            if summary is None:
                continue
            mode = summary['mode'].split(':')[0]
            stats[mode].append(summary)
            chosen[mode].update(d['strategy'] for d in decisions)
            f.write(json.dumps(summary) + '\n')
    for mode, s in stats.items():
        ko = sum(x['win'] and x['reason'] == 'KO' for x in s)
        lost = sum(not x['win'] and x['reason'] == 'KO' for x in s)
        print(f'{mode:8s} wins {sum(x["win"] for x in s)}/{len(s)} (KO won {ko}, KO lost {lost}), '
              f'own falls {sum(x["falls"] for x in s)}, opponent falls {sum(x["opp_falls"] for x in s)}, '
              f'decisions {dict(chosen[mode])}')
