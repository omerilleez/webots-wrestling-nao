"""Baseline copy of the first controller version (before the fall-reduction changes of 2026-12-10),
kept to compare versions in local test batches. Uses gait.py / vision.py from ../participant with
the balance shift disabled (Gait defaults), which reproduces the original behaviour."""

import math
import os
import sys

sys.path.append('..')
sys.path.append(os.path.join('..', 'participant'))
from controller import Robot, Motion  # noqa: E402

from gait import Gait, Imu  # noqa: E402
from vision import Vision  # noqa: E402

ARM_JOINTS = ['ShoulderPitch', 'ShoulderRoll', 'ElbowYaw', 'ElbowRoll']
# left arm values; the right arm mirrors roll and yaw
ARM_POSES = {
    'walk': [1.45, 0.25, -1.2, -0.5],
    'push': [0.25, 0.0, -1.57, -0.05],
}


class Wrestler(Robot):
    VISION_PERIOD = 4  # control steps between two camera images

    def __init__(self):
        Robot.__init__(self)
        self.ts = int(self.getBasicTimeStep())
        self.opponent_color = 'red' if self.getName() == 'opponent' else 'blue'
        self.imu = Imu(self, self.ts)
        self.gait = Gait(self, self.ts, self.imu)
        self.vision = Vision(self, self.ts * self.VISION_PERIOD, self.opponent_color)
        self.motions = {n: Motion(f'../motions/{n}.motion') for n in ('GetUpFront', 'GetUpBack', 'Stand', 'StandUpFromFront')}
        self.arms = {s: [self.getDevice(s + j) for j in ARM_JOINTS] for s in 'LR'}
        self.head = [self.getDevice('HeadYaw'), self.getDevice('HeadPitch')]
        self.arm_pose = None

        self.state = 'RUN'
        self.motion = None
        self.motion_started = 0.0
        self.opponent = None
        self.last_seen = -10.0
        self.last_bearing = 0.0
        self.last_distance = 2.0
        self.search_dir = 1  # +1 left
        self.border = (None, None, None)
        self.avoid_until = 0.0
        self.avoid_dir = 1
        self.backoff_until = 0.0
        self.last_contact = -10.0
        self.step_count = 0

        tag = os.environ.get('WRESTLING_TAG')
        self.log_file = None
        if tag:  # local test runs only
            path = os.path.join('..', '..', 'tools', 'results', f'{tag}_{self.getName()}.log')
            self.log_file = open(path, 'w')
        self.last_log = -1.0

    # ------------------------------------------------------------------ helpers
    def log(self, text, force=False):
        t = self.getTime()
        if self.log_file and (force or t - self.last_log >= 0.25):
            self.last_log = t
            a = self.imu.acc_avg
            self.log_file.write(f'{t:6.2f} {text} | acc={a[0]:+.1f},{a[1]:+.1f},{a[2]:+.1f} '
                                f'rp={math.degrees(self.imu.roll):+.0f},{math.degrees(self.imu.pitch):+.0f}\n')
            self.log_file.flush()

    def set_arms(self, pose):
        if pose == self.arm_pose:
            return
        self.arm_pose = pose
        values = ARM_POSES[pose]
        for m, v in zip(self.arms['L'], values):
            m.setPosition(v)
        mirror = [values[0], -values[1], -values[2], -values[3]]
        for m, v in zip(self.arms['R'], mirror):
            m.setPosition(v)

    def play(self, name):
        if self.motion:
            self.motion.stop()
        self.motion = self.motions[name]
        self.motion.setTime(0)
        self.motion.play()
        self.motion_started = self.getTime()

    # ------------------------------------------------------------------ main loop
    def run(self):
        for m in self.head:
            m.setPosition(0)
        self.set_arms('walk')
        while self.step(self.ts) != -1:
            self.step_count += 1
            self.imu.update()
            if self.step_count % self.VISION_PERIOD == 1:
                self.vision.grab()
                self.opponent = self.vision.opponent()
                self.border = self.vision.border()
                if self.opponent is not None:
                    self.last_seen = self.getTime()
                    self.last_bearing = self.opponent.bearing
                    self.last_distance = self.opponent.distance
            if self.state == 'GETUP':
                self.get_up()
            else:
                fall = self.imu.fall_state()
                if fall and self.getTime() > 1.0:
                    self.start_get_up(fall)
                else:
                    self.fight()

    # ------------------------------------------------------------------ falls
    def start_get_up(self, fall):
        self.state = 'GETUP'
        self.arm_pose = None
        self.log(f'FALL {fall}', force=True)
        self.fall_side = fall
        self.motion = None

    def get_up(self):
        fall = self.imu.fall_state()
        if self.motion is None:
            if fall in ('left', 'right'):
                # push with the arm under the body to roll onto the back
                if fall == 'right':
                    self.arms['R'][1].setPosition(-1.2)
                else:
                    self.arms['L'][1].setPosition(1.2)
                return
            # the get-up motions were authored with the elbow yaw at its default (0) position
            self.arms['L'][2].setPosition(0)
            self.arms['R'][2].setPosition(0)
            if fall == 'front':
                self.play(os.environ.get('FRONT_MOTION', 'GetUpFront'))
            elif fall == 'back':
                self.play('GetUpBack')
            else:
                self.play('Stand')
            self.log(f'play {self.motion_name()} ({fall})', force=True)
            return
        if not self.motion_over():
            return
        if self.motion is self.motions['Stand']:
            self.motion = None
            self.state = 'RUN'
            self.set_arms('walk')
            self.log('back on feet', force=True)
            return
        # get-up motion finished: stand if upright, otherwise try again
        self.motion = None
        if fall is None:
            self.play('Stand')

    def motion_over(self):
        # Motion.isOver() turns true too early in recent Webots versions: use the motion duration
        return self.getTime() - self.motion_started >= self.motion.getDuration() / 1000.0 + 0.05

    def motion_name(self):
        for k, v in self.motions.items():
            if v is self.motion:
                return k
        return None

    # ------------------------------------------------------------------ fighting
    def fight(self):
        t = self.getTime()
        opp = self.opponent if t - self.last_seen < 0.3 else None
        b_center, b_left, b_right = self.border

        # 1. ring border close ahead: back off / turn away, except when pushing the opponent
        #    towards it (it then stands between us and the border)
        if opp is not None and not opp.lying and opp.distance < 0.5:
            self.last_contact = t
        in_contact = t - self.last_contact < 1.0
        pushing = (opp is not None and not opp.lying and abs(opp.bearing) < 0.35
                   and (b_center is None or opp.distance < b_center + 0.15))
        if b_center is not None and b_center < 0.22:
            self.backoff_until = t + 0.8
            self.avoid_dir = 1 if (b_left or 9) > (b_right or 9) else -1
        elif b_center is not None and b_center < 0.32 and not in_contact and not pushing:
            self.backoff_until = t + 0.8
            self.avoid_dir = 1 if (b_left or 9) > (b_right or 9) else -1
        if t < self.backoff_until:
            self.set_arms('walk')
            self.gait.walk(0.6, heading=math.pi)
            self.log(f'BACKOFF border={self._fmt(self.border)}')
            if t + 0.05 >= self.backoff_until:
                self.avoid_until = t + 1.5
            return
        if b_center is not None and b_center < 0.5 and not in_contact and not pushing and t > 2.0:
            self.avoid_until = max(self.avoid_until, t + 0.5)
            self.avoid_dir = 1 if (b_left or 9) > (b_right or 9) else -1
        if t < self.avoid_until:
            self.set_arms('walk')
            self.gait.walk(1.0, radius=-0.05 * self.avoid_dir)
            self.log(f'AVOID dir={self.avoid_dir} border={self._fmt(self.border)}')
            return

        # 2. opponent not visible: turn on the spot towards where it was last seen
        if opp is None:
            self.set_arms('walk')
            if t - self.last_seen > 0.6:
                direction = 1 if self.last_bearing >= 0 else -1
                self.gait.walk(1.0, radius=-0.05 * direction)
                self.log(f'SEARCH dir={direction}')
            else:
                self.gait.walk(0.5)
                self.log('LOST briefly')
            return

        # 3. opponent lying on the ground: do not walk onto it
        if opp.lying:
            self.set_arms('walk')
            if opp.distance < 0.55:
                self.gait.walk(0.6, heading=math.pi)
                self.log(f'DOWN backoff {opp}')
            else:
                self.gait.walk(0.0, radius=self._steer(opp.bearing))
                self.log(f'DOWN watch {opp}')
            return

        # 4. chase and push
        radius = self._steer(opp.bearing)
        if opp.distance < 0.55:
            self.set_arms('push')
            self.gait.walk(1.0, radius=radius)
            self.log(f'PUSH {opp}')
        else:
            self.set_arms('walk')
            self.gait.walk(1.0, radius=radius)
            self.log(f'CHASE {opp} border={self._fmt(self.border)}')

    @staticmethod
    def _steer(bearing):
        """Gait turning radius from the opponent bearing (> 0 on the left)."""
        if abs(bearing) < 0.04:
            return None
        if abs(bearing) > 0.5:
            return -0.05 if bearing > 0 else 0.05  # turn in place
        radius = max(0.15, 0.1 / abs(bearing))
        return -radius if bearing > 0 else radius

    @staticmethod
    def _fmt(border):
        return '/'.join('-' if b is None else f'{b:.2f}' for b in border)


wrestler = Wrestler()
wrestler.run()
