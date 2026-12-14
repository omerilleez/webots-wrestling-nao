"""Debug controller to design a face-down recovery: roll onto the back, then play GetUpBack.

Environment (local tests only):
    LAB_SEQ   JSON list of [time_s, {joint: position}] keyframes, applied from the moment a
              face-down fall is detected (times are relative to that moment).
    LAB_TAG   log file name (tools/results/<tag>_lab.log).
The log has one line per 0.1 s with the averaged gravity vector and the fall state.
"""

import json
import os
import sys

sys.path.append('..')
sys.path.append(os.path.join('..', 'participant'))
from controller import Robot, Motion  # noqa: E402
from gait import Imu  # noqa: E402

robot = Robot()
ts = int(robot.getBasicTimeStep())
imu = Imu(robot, ts)
seq = json.loads(os.environ.get('LAB_SEQ', '[]'))
tag = os.environ.get('WRESTLING_TAG', 'lab')
log = open(os.path.join('..', '..', 'tools', 'results', f'{tag}_lab.log'), 'w')
getup_back = Motion(os.path.join('..', 'motions', 'GetUpBack.motion'))
stand = Motion(os.path.join('..', 'motions', 'Stand.motion'))
lab_motion = os.environ.get('LAB_MOTION')  # play this motion instead of the keyframes
WATCH = ['LShoulderPitch', 'LShoulderRoll', 'LElbowRoll', 'LHipYawPitch', 'LHipPitch', 'LKneePitch', 'LAnklePitch']
sensors = {}
for j in WATCH:
    sensors[j] = robot.getDevice(j + 'S')
    sensors[j].enable(ts)

phase = 'WAIT'
t0 = None
next_key = 0
last_log = -1.0
motion_start = None
back_since = None
while robot.step(ts) != -1:
    imu.update()
    t = robot.getTime()
    fall = imu.fall_state()
    if phase == 'WAIT' and t > float(os.environ.get('LAB_START', '0.8')) and fall in (('front', 'back') if lab_motion else ('front',)):
        phase, t0 = 'ROLL', t
        log.write(f'{t:6.2f} START roll\n')
        if lab_motion:
            for side in 'LR':
                robot.getDevice(side + 'ElbowYaw').setPosition(0)
            m = Motion(os.path.join('..', 'motions', lab_motion + '.motion'))
            m.setTime(0)
            m.play()
    if phase == 'ROLL' and lab_motion:
        if t - t0 > m.getDuration() / 1000.0 + 0.05:
            phase = 'DONE'
            stand.setTime(0)
            stand.play()
            log.write(f'{t:6.2f} {lab_motion} done, fall={fall}\n')
    if phase == 'ROLL' and not lab_motion:
        while next_key < len(seq) and t - t0 >= seq[next_key][0]:
            for name, value in seq[next_key][1].items():
                robot.getDevice(name).setPosition(value)
            log.write(f'{t:6.2f} key {next_key}\n')
            next_key += 1
        a = imu.acc_avg
        flat_back = a[0] > 7.5 and a[2] > -3.0
        back_since = (back_since or t) if flat_back else None
        if back_since is not None and t - back_since >= 0.2:
            phase = 'GETUP'
            for s in 'LR':
                robot.getDevice(s + 'ElbowYaw').setPosition(0)
            getup_back.setTime(0)
            getup_back.play()
            motion_start = t
            log.write(f'{t:6.2f} ON BACK after {t - t0:.2f}s -> GetUpBack\n')
    if phase == 'GETUP' and t - motion_start > getup_back.getDuration() / 1000.0 + 0.05:
        phase = 'DONE'
        stand.setTime(0)
        stand.play()
        log.write(f'{t:6.2f} GetUpBack done, fall={fall}\n')
    if t - last_log >= 0.1:
        last_log = t
        a = imu.acc_avg
        joints = ' '.join(f'{j[1:]}={sensors[j].getValue():+.2f}' for j in WATCH)
        log.write(f'{t:6.2f} {phase:5s} acc={a[0]:+5.1f},{a[1]:+5.1f},{a[2]:+5.1f} fall={fall} {joints}\n')
        log.flush()
