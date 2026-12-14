"""Debug controller: stand (or walk in place) with a fixed foot shift and log the torso pitch.
LEAN (m) and WALK (amplitude, empty = stand still) come from the environment."""
import os
import sys

sys.path.append('..')
sys.path.append(os.path.join('..', 'participant'))
from controller import Robot  # noqa: E402
from gait import Gait, Imu  # noqa: E402

robot = Robot()
ts = int(robot.getBasicTimeStep())
imu = Imu(robot, ts)
gait = Gait(robot, ts, imu)
gait.lean = float(os.environ.get('LEAN', '0'))
walk = os.environ.get('WALK')
tag = os.environ.get('WRESTLING_TAG', 'lean')
log = open(os.path.join('..', '..', 'tools', 'results', f'{tag}_lean.log'), 'w')
last = -1
while robot.step(ts) != -1:
    imu.update()
    if walk:
        gait.walk(float(walk))
    else:
        gait.stand()
    t = robot.getTime()
    if t - last >= 0.5:
        last = t
        log.write(f'{t:5.1f} pitch={imu.pitch * 57.3:+5.1f} acc={imu.acc_avg[0]:+.2f},{imu.acc_avg[2]:+.2f}\n')
        log.flush()
