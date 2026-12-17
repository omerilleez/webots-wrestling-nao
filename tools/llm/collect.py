"""Collect training data: play matches with random (or fixed) strategies and label every decision with
what happened afterwards.

    python tools/llm/collect.py --modes random --reps 8 --out tools/llm/data/decisions.jsonl

Matches use small random start shifts (see tools/batch.py). Seeds from 1000 on are reserved for the
final evaluation (tools/llm/evaluate.py), so the test matches never appear in the training data.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import batch  # noqa: E402
import run_match  # noqa: E402

RESULTS = os.path.join(run_match.ROOT, 'tools', 'results')
HORIZON = 10.0  # s: a decision is judged by what happens in this time


def play(label, opp, side, rep, mode, duration):
    """One match of our robot; returns the summary and its labelled decisions."""
    red, blue = ('participant', opp) if side == 'red' else (opp, 'participant')
    red_pos, blue_pos = batch.start_positions(opp, side, rep, 1.0)
    tag = f'{label}_{side}_{opp}_{rep}'
    r = run_match.run(red, blue, tag, duration, red_pos=red_pos, blue_pos=blue_pos,
                      extra_env={'STRATEGY': mode, 'COMMENTARY': '0'})
    if r is None:
        return None, []
    me = 0 if side == 'red' else 1
    win = r['winner'] == side
    summary = {'tag': tag, 'opp': opp, 'side': side, 'rep': rep, 'mode': mode, 'win': win, 'reason': r['reason'],
               'time': r['time'], 'falls': r['falls'][me], 'opp_falls': r['falls'][1 - me]}
    name = 'participant' if side == 'red' else 'opponent'
    with open(os.path.join(RESULTS, f'{tag}_{name}.decisions.jsonl'), encoding='utf-8') as f:
        decisions = [json.loads(line) for line in f]
    traj = r['traj']
    mine, other = 3 + 4 * me, 3 + 4 * (1 - me)  # head height columns
    for d in decisions:
        later = [row for row in traj if d['t'] < row[0] <= d['t'] + HORIZON]
        n = max(len(later), 1)
        # how much longer the opponent was down than we were, plus a share of the match result
        down = lambda c: sum(row[c] < 0.45 for row in later) / n  # noqa: E731
        d['reward'] = round(down(other) - down(mine) + 0.3 * (1 if win else -1), 3)
        d.update(match=tag, opp=opp, side=side, mode=mode)
    return summary, decisions


def play_all(jobs, games):
    with ThreadPoolExecutor(jobs) as ex:
        return list(ex.map(lambda g: play(*g), games))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--modes', nargs='+', default=['random'])
    ap.add_argument('--opponents', nargs='+', default=batch.DEFAULT_OPPONENTS)
    ap.add_argument('--reps', type=int, default=4)
    ap.add_argument('--first-rep', type=int, default=0)
    ap.add_argument('--duration', type=float, default=60)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    games = []
    for rep in range(a.first_rep, a.first_rep + a.reps):
        for mode in a.modes:
            for opp in a.opponents:
                for side in ('red', 'blue'):
                    m = f'random:{opp}{side}{rep}' if mode == 'random' else mode
                    games.append((f'col_{mode}', opp, side, rep, m, a.duration))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as ex, open(a.out, 'a', encoding='utf-8') as f:
        for summary, decisions in ex.map(lambda g: play(*g), games):
            if summary is None:
                continue
            print(json.dumps(summary), flush=True)
            for d in decisions:
                f.write(json.dumps(d, ensure_ascii=False) + '\n')
            f.flush()
