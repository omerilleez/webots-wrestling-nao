"""Run a set of matches in parallel and summarize the results from our controller's point of view.

    python tools/batch.py --label v2                      # default opponent set, both sides
    python tools/batch.py --label v2 --opponents opponent opp_fatima --duration 90 --jobs 4
    python tools/batch.py --label v2 --repeat 3 --jitter 1    # 3 slightly different starts per game

The simulation is deterministic: replaying a game from the same start gives the same result. With
--jitter the start positions are shifted a little (a few cm, a few degrees), from a seed made of the
game and the repetition only, so two controller versions (--me) play from exactly the same starts.
"""

import argparse
import math
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_match  # noqa: E402

DEFAULT_OPPONENTS = ['opponent', 'opp_david', 'opp_eve', 'opp_fatima', 'stand']
JITTER_XY = 0.03   # m
JITTER_YAW = 0.1   # rad


def start_positions(opp, side, rep, scale):
    if not scale:
        return None, None
    rng = random.Random(f'{opp}/{side}/{rep}')
    red = [-0.88 + rng.uniform(-1, 1) * JITTER_XY * scale, rng.uniform(-1, 1) * JITTER_XY * scale,
           rng.uniform(-1, 1) * JITTER_YAW * scale]
    blue = [0.88 + rng.uniform(-1, 1) * JITTER_XY * scale, rng.uniform(-1, 1) * JITTER_XY * scale,
            math.pi + rng.uniform(-1, 1) * JITTER_YAW * scale]
    return [round(v, 4) for v in red], [round(v, 4) for v in blue]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True)
    ap.add_argument('--me', default='participant')
    ap.add_argument('--opponents', nargs='*', default=DEFAULT_OPPONENTS)
    ap.add_argument('--duration', type=float, default=180)
    ap.add_argument('--jobs', type=int, default=4, help='parallel Webots instances (keep it at 4 or less)')
    ap.add_argument('--sides', default='red,blue')
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--jitter', type=float, default=0.0, help='scale of the random start shifts (0 = none)')
    ap.add_argument('--webots', choices=sorted(run_match.WEBOTS_HOMES), default=run_match.DEFAULT_VERSION)
    a = ap.parse_args()

    games = []
    for rep in range(a.repeat):
        for opp in a.opponents:
            for side in a.sides.split(','):
                red, blue = (a.me, opp) if side == 'red' else (opp, a.me)
                red_pos, blue_pos = start_positions(opp, side, rep, a.jitter)
                games.append((side, opp, f'{a.label}_{side}_{opp}_{rep}', red, blue, red_pos, blue_pos))

    def play(g):
        side, opp, tag, red, blue, red_pos, blue_pos = g
        return g, run_match.run(red, blue, tag, a.duration, version=a.webots, red_pos=red_pos, blue_pos=blue_pos)

    wins = 0
    falls = 0
    lines = []
    with ThreadPoolExecutor(a.jobs) as ex:
        for (side, opp, tag, *_), r in ex.map(play, games):
            if r is None:
                lines.append(f'{tag:40s} ERROR')
                continue
            me = 0 if side == 'red' else 1
            won = r['winner'] == side
            wins += won
            falls += r['falls'][me]
            lines.append(f'{tag:40s} {"WIN " if won else "LOSS"} {r["reason"]:8s} t={r["time"]:6.1f} '
                         f'cov me={r["coverage"][me]:.2f} opp={r["coverage"][1 - me]:.2f} '
                         f'falls me={r["falls"][me]} opp={r["falls"][1 - me]}')
    print('\n'.join(lines))
    print(f'TOTAL {wins}/{len(games)} wins, {falls} falls of ours')


if __name__ == '__main__':
    main()
