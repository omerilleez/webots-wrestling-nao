"""Local test referee: same rules as controllers/referee/referee.py, plus
- a JSON result file (path from env WRESTLING_RESULT),
- a trajectory log of both heads,
- optional camera-free ground truth for debugging,
- simulationQuit at the end so batch runs terminate.
Not used by the official competition (only the participant folder matters there)."""

import json
import math
import os
import sys
import traceback

# Paths are relative to this controller's folder: the absolute project path may contain
# non-ASCII characters that get mangled when Webots passes environment variables.
RESULT_PATH = os.path.join('..', '..', 'tools', 'results', os.environ.get('WRESTLING_TAG', 'last') + '.json')
_DIAG = RESULT_PATH + '.diag'
with open(_DIAG, 'w') as _f:
    _f.write(f'started python {sys.version} cwd={os.getcwd()}' + chr(10))
try:
    from controller import Supervisor
except Exception:
    with open(_DIAG, 'a') as _f:
        _f.write(traceback.format_exc())
    raise


GAME_DURATION = int(float(os.environ.get('WRESTLING_DURATION', 180)) * 1000)


class TestReferee(Supervisor):
    def run(self):
        time_step = int(self.getBasicTimeStep())
        nodes = [self.getFromDef('WRESTLER_RED'), self.getFromDef('WRESTLER_BLUE')]
        heads = [n.getFromProtoDef('HEAD_SLOT') for n in nodes]
        mins = [list(h.getPosition()) for h in heads]
        maxs = [list(h.getPosition()) for h in heads]
        coverage = [0.0, 0.0]
        ko_count = [0, 0]
        max_ko = [0, 0]
        falls = [0, 0]
        was_down = [False, False]
        traj = []
        t = 0
        progress = RESULT_PATH + '.progress'
        wall0 = __import__('time').time()
        while self.step(time_step) != -1:
            if t % 5000 == 0:
                with open(progress, 'w') as f:
                    f.write(f'sim {t / 1000:.0f}s wall {__import__("time").time() - wall0:.1f}s')
            for i in range(2):
                p = heads[i].getPosition()
                other_h = heads[1 - i].getPosition()[2]
                if abs(p[0]) < 1 and abs(p[1]) < 1:
                    box = [0, 0]
                    for j in range(2):
                        if p[j] < mins[i][j]:
                            mins[i][j] = p[j]
                        elif p[j] > maxs[i][j]:
                            maxs[i][j] = p[j]
                        box[j] = maxs[i][j] - mins[i][j]
                    coverage[i] = math.sqrt(box[0] ** 2 + box[1] ** 2)
                if p[2] < other_h and (p[2] < 0.45 or abs(p[0]) > 1 or abs(p[1]) > 1 or p[2] > 1.05):
                    ko_count[i] += time_step
                elif p[2] > 0.45:
                    ko_count[i] = 0
                max_ko[i] = max(max_ko[i], ko_count[i])
                down = p[2] < 0.35
                if down and not was_down[i]:
                    falls[i] += 1
                was_down[i] = down
            if t % 250 == 0:
                row = [t / 1000]
                for i in range(2):
                    p = heads[i].getPosition()
                    r = nodes[i].getOrientation()
                    yaw = math.atan2(r[3], r[0])
                    row += [round(p[0], 3), round(p[1], 3), round(p[2], 3), round(yaw, 3)]
                traj.append(row)
            if t > GAME_DURATION or ko_count[0] > 10000 or ko_count[1] > 10000:
                break
            t += time_step

        if ko_count[0] > 10000 and ko_count[0] > ko_count[1]:
            winner, reason = 'blue', 'KO'
        elif ko_count[1] > 10000 and ko_count[1] > ko_count[0]:
            winner, reason = 'red', 'KO'
        else:
            winner = 'red' if coverage[0] > coverage[1] else 'blue'
            reason = 'coverage'
        result = {
            'winner': winner, 'reason': reason, 'time': t / 1000,
            'coverage': [round(c, 3) for c in coverage],
            'max_ko_count': max_ko, 'falls': falls,
            'traj_columns': ['t', 'rx', 'ry', 'rz', 'ryaw', 'bx', 'by', 'bz', 'byaw'],
            'traj': traj,
        }
        print('RESULT', json.dumps({k: v for k, v in result.items() if not k.startswith('traj')}))
        with open(RESULT_PATH, 'w') as f:
            json.dump(result, f)
        if os.environ.get('WRESTLING_KEEP_OPEN'):
            self.simulationSetMode(self.SIMULATION_MODE_PAUSE)  # watching: keep the window on the final position
        else:
            self.simulationQuit(0)


try:
    TestReferee().run()
except Exception:
    with open(_DIAG, 'a') as _f:
        _f.write(traceback.format_exc())
    raise
