"""Run local wrestling matches headless in Webots and print the results.

Usage examples (from the repository root):
    python tools/run_match.py                         # participant (red) vs opponent (blue)
    python tools/run_match.py --blue opp_fatima       # vs the Fatima example
    python tools/run_match.py --red opp_fatima --blue participant   # our controller on the blue side
    python tools/run_match.py --blue opp_fatima --duration 60 --realtime

Each run writes tools/results/<tag>.json (outcome + head trajectories) and <tag>.log (controller output).
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# R2023b is the version the competition runner uses; it was extracted (not installed) next to R2027a.
WEBOTS_HOMES = {
    '2023b': os.path.expandvars(r'%USERPROFILE%\Webots-R2023b'),
    '2027a': os.path.expandvars(r'%LOCALAPPDATA%\Programs\Webots'),
}
WEBOTS_BINS = {'2023b': r'msys64\mingw64\bin\webots.exe', '2027a': r'msys64\ucrt64\bin\webots.exe'}
DEFAULT_VERSION = os.environ.get('WEBOTS_VERSION', '2023b')
STALL_TIMEOUT = 60  # s of wall time without referee progress before a run is considered frozen


def webots_exe(version):
    return os.path.join(WEBOTS_HOMES[version], WEBOTS_BINS[version])


_port_lock = threading.Lock()
_next_port = [20000 + (os.getpid() % 500) * 20]


def free_port():
    """A distinct TCP port per Webots instance: parallel runs on the default port 1234 can attach
    controllers to the wrong simulation."""
    with _port_lock:
        while True:
            port = _next_port[0]
            _next_port[0] += 2
            with socket.socket() as s:
                try:
                    s.bind(('127.0.0.1', port))
                    return port
                except OSError:
                    continue


def make_world(red, blue, tag, sync, red_pos=None, blue_pos=None, referee='test_referee'):
    with open(os.path.join(ROOT, 'worlds', 'wrestling.wbt'), encoding='utf-8') as f:
        world = f.read()
    # both names at once: replacing one after the other gave both robots our controller when red == 'opponent'
    world = world.replace('controller "participant"', 'controller "@RED@"').replace('controller "opponent"', 'controller "@BLUE@"')
    world = world.replace('@RED@', red).replace('@BLUE@', blue)
    if sync:
        world = world.replace('synchronization FALSE', 'synchronization TRUE')
    # The WrestlingReferee proto robot does not start its controller in recent Webots versions,
    # so the display is kept without controller and a plain supervisor robot runs the test referee.
    world = world.replace('WrestlingReferee {', 'WrestlingReferee {\n  controller "<none>"')
    world += f'Robot {{\n  name "test referee"\n  controller "{referee}"\n  supervisor TRUE\n}}\n'
    if red_pos and len(red_pos) == 7:  # x y z ax ay az angle
        world = world.replace('translation -0.88 0 0.384',
                              'translation {} {} {}\n  rotation {} {} {} {}'.format(*red_pos), 1)
    elif red_pos:
        world = world.replace('translation -0.88 0 0.384', f'translation {red_pos[0]} {red_pos[1]} 0.384\n  rotation 0 0 1 {red_pos[2]}', 1)
    if blue_pos:
        world = re.sub(r'translation 0\.88 0 0\.384\n  rotation [^\n]*',
                       f'translation {blue_pos[0]} {blue_pos[1]} 0.384\n  rotation 0 0 1 {blue_pos[2]}', world, 1)
    path = os.path.join(ROOT, 'worlds', f'_test_{tag}.wbt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(world)
    return path


def run(*args, retries=2, **kwargs):
    """Play one match; replay it when Webots quit before the end (happens now and then when
    several instances run in parallel: the referee then reports a game shorter than requested)."""
    duration = kwargs.get('duration', args[3] if len(args) > 3 else 180)
    tag = kwargs.get('tag', args[2] if len(args) > 2 else None)
    for attempt in range(retries + 1):
        result = _run_once(*args, **kwargs)
        complete = result is not None and (result['reason'] == 'KO' or result['time'] >= duration - 0.5)
        if complete or attempt == retries:
            return result
        print(f'[{tag}] incomplete run (Webots quit early), retrying')
    return result


def _run_once(red, blue, tag=None, duration=180, realtime=False, render=False, sync=True, timeout=900,
              red_pos=None, blue_pos=None, extra_env=None, referee='test_referee', version=None):
    version = version or DEFAULT_VERSION
    tag = tag or f'{red}_vs_{blue}_{int(time.time())}'
    os.makedirs(os.path.join(ROOT, 'tools', 'results'), exist_ok=True)
    result_path = os.path.join(ROOT, 'tools', 'results', f'{tag}.json')
    log_path = os.path.join(ROOT, 'tools', 'results', f'{tag}.log')
    if os.path.exists(result_path):
        os.remove(result_path)
    world = make_world(red, blue, tag, sync, red_pos, blue_pos, referee)
    env = dict(os.environ)
    env['WRESTLING_RESULT'] = result_path
    env['WRESTLING_DURATION'] = str(duration)
    env['WRESTLING_TAG'] = tag
    env['WEBOTS_HOME'] = WEBOTS_HOMES[version]
    if extra_env:
        env.update(extra_env)
    cmd = [webots_exe(version), '--batch', '--stdout', '--stderr', f'--port={free_port()}',
           '--mode=' + ('realtime' if realtime else 'fast')]
    if not render:
        cmd += ['--no-rendering', '--minimize']
    cmd.append(world)
    start = time.time()
    progress = result_path + '.progress'  # the referee rewrites it every 5 simulated seconds
    if os.path.exists(progress):
        os.remove(progress)
    with open(log_path, 'w', encoding='utf-8', errors='replace') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        while proc.poll() is None:
            time.sleep(1)
            now = time.time()
            last = os.path.getmtime(progress) if os.path.exists(progress) else start
            if now - last > STALL_TIMEOUT or now - start > timeout:
                # Webots sometimes freezes at startup when several instances start together
                print(f'[{tag}] {"stalled" if now - last > STALL_TIMEOUT else "TIMEOUT"}, killing Webots')
                proc.kill()
                proc.wait()
    elapsed = time.time() - start
    for p in (world, os.path.join(ROOT, 'worlds', f'._test_{tag}.wbproj')):
        if os.path.exists(p):
            os.remove(p)
    if not os.path.exists(result_path):
        print(f'[{tag}] no result, see {log_path}')
        return None
    with open(result_path) as f:
        result = json.load(f)
    summary = {k: v for k, v in result.items() if not k.startswith('traj')}
    print(f'[{tag}] R{version} {elapsed:.0f}s wall  {json.dumps(summary)}')
    return result


def parse_pos(s):
    return [float(v) for v in s.split(',')] if s else None


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--red', default='participant')
    ap.add_argument('--blue', default='opponent')
    ap.add_argument('--tag')
    ap.add_argument('--referee', default='test_referee')
    ap.add_argument('--duration', type=float, default=180)
    ap.add_argument('--realtime', action='store_true')
    ap.add_argument('--render', action='store_true')
    ap.add_argument('--watch', action='store_true',
                    help='to watch a match: visible window, real time, no replay, window stays open at the end')
    ap.add_argument('--async', dest='sync', action='store_false', help='keep synchronization FALSE like the real runner')
    ap.add_argument('--red-pos', help='x,y,yaw or x,y,z,ax,ay,az,angle')
    ap.add_argument('--blue-pos', help='x,y,yaw')
    ap.add_argument('--webots', choices=sorted(WEBOTS_HOMES), default=DEFAULT_VERSION,
                    help='Webots version to run (default: %(default)s, the competition version)')
    a = ap.parse_args()
    if a.watch:
        os.environ['WRESTLING_KEEP_OPEN'] = '1'
        STALL_TIMEOUT = 10 ** 6  # the user may pause the simulation
        r = _run_once(a.red, a.blue, a.tag or 'watch', a.duration, True, True, a.sync,
                      red_pos=parse_pos(a.red_pos), blue_pos=parse_pos(a.blue_pos), referee=a.referee,
                      version=a.webots, timeout=24 * 3600)
        sys.exit(0)
    r = run(a.red, a.blue, a.tag, a.duration, a.realtime, a.render, a.sync,
            red_pos=parse_pos(a.red_pos), blue_pos=parse_pos(a.blue_pos), referee=a.referee,
            version=a.webots)
    sys.exit(0 if r else 1)
