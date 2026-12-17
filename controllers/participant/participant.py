"""Wrestling controller for the NAO robot.

Strategy
- walk at full speed towards the opponent (located by its team color in both cameras),
- when in contact range, raise the arms forward and keep walking to push it over / off the ring,
- stop and turn away when the ring border gets close (bottom camera), unless the opponent is
  being pushed (it then hides the border),
- keep away from a lying opponent (do not trip on it) while it is counted down,
- detect falls with the accelerometer and get up with the get-up motions,
- every 2 s a tiny language model fine-tuned on our own matches reads the situation as Turkish text and
  chooses how to approach a standing opponent (attack, slow, wait, go around): see strategist.py.
"""

import math
import os
import sys

import numpy as np

sys.path.append('..')
from controller import Robot, Motion  # noqa: E402

from gait import Gait, Imu  # noqa: E402
from vision import Vision  # noqa: E402
from tiny_gpt2 import HERE as LLM_DIR, Tokenizer, TinyGPT2  # noqa: E402
from commentator import Commentator  # noqa: E402
from strategist import Strategist  # noqa: E402

ARM_JOINTS = ['ShoulderPitch', 'ShoulderRoll', 'ElbowYaw', 'ElbowRoll']
# left arm values; the right arm mirrors roll and yaw
ARM_POSES = {
    'walk': [1.45, 0.25, -1.2, -0.5],
    'push': [0.25, 0.0, -1.57, -0.05],
    'brace': [0.6, 0.15, -1.57, -0.05],  # arms forward and down: moves the centre of mass forward
}
# relaxed lying pose before a get-up motion (the motions were authored from this pose); right side mirrored
RELAX = {'ShoulderPitch': 0.0, 'ShoulderRoll': 0.0, 'ElbowYaw': 0.0, 'ElbowRoll': -0.04,
         'HipYawPitch': 0.0, 'HipRoll': 0.0, 'HipPitch': 0.0, 'KneePitch': 0.0, 'AnklePitch': 0.0, 'AnkleRoll': 0.0}
PITCH_GAIN = float(os.environ.get('PITCH_GAIN', 0.05))  # foot shift (m) per rad of torso pitch, moves the hips over the feet
PUSH_LEAN = float(os.environ.get('PUSH_LEAN', -0.01))  # feet slightly behind the hips while pushing
BRACE_PITCH = float(os.environ.get('BRACE_PITCH', 0.26))  # rad of backward tilt that triggers the brace reflex
BRACE_MODE = os.environ.get('BRACE_MODE', 'stand')  # 'stand' (stop stepping) or 'step' (small forward steps)
TILTED = 0.35       # rad: above this, the camera view is too tilted to judge whether the opponent lies


class Wrestler(Robot):
    VISION_PERIOD = 4  # control steps between two camera images

    def __init__(self):
        Robot.__init__(self)
        self.ts = int(self.getBasicTimeStep())
        self.opponent_color = 'red' if self.getName() == 'opponent' else 'blue'
        self.imu = Imu(self, self.ts)
        self.gait = Gait(self, self.ts, self.imu)
        self.gait.pitch_gain = PITCH_GAIN
        self.vision = Vision(self, self.ts * self.VISION_PERIOD, self.opponent_color)
        self.motions = {n: Motion(f'../motions/{n}.motion') for n in ('GetUpFront', 'GetUpBack', 'Stand', 'StandUpFromFront')}
        self.arms = {s: [self.getDevice(s + j) for j in ARM_JOINTS] for s in 'LR'}
        self.head = [self.getDevice('HeadYaw'), self.getDevice('HeadPitch')]
        self.arm_pose = None

        self.state = 'RUN'
        self.getup_phase = None
        self.phase_start = 0.0
        self.fall_side = None
        self.recovered_at = -10.0
        self.fall_time = 0.0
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
        self.amp_cap = 1.0
        self.brace_until = -1.0

        tag = os.environ.get('WRESTLING_TAG')
        self.log_file = None
        if tag:  # local test runs only
            path = os.path.join('..', '..', 'tools', 'results', f'{tag}_{self.getName()}.log')
            self.log_file = open(path, 'w')
        self.last_log = -1.0
        my_color = 'blue' if self.opponent_color == 'red' else 'red'
        try:
            tok, model = Tokenizer(LLM_DIR), TinyGPT2(LLM_DIR)  # tiny Turkish LLM
        except Exception as e:  # the robot also fights without its language model
            tok = model = None
            self.comment(f'[llm] yüklenemedi: {e!r}')
        self.commentator = Commentator(my_color, self.comment, tok, model)  # background thread
        self.strategist = Strategist(tok, model, path[:-4] + '.decisions.jsonl' if tag else None)
        self.fall_times = []
        self.opp_downs = 0
        self.opp_was_lying = False

    # ------------------------------------------------------------------ helpers
    def comment(self, text):
        print(text, flush=True)
        if self.log_file:
            self.log_file.write(text + '\n')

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
        self.commentator.say('start', 0.0)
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
        """Fall detected: relax every joint (lie flat) and let the body settle before a get-up motion."""
        if self.state != 'GETUP':
            self.fall_time = self.getTime()
            self.fall_times.append(self.fall_time)
            self.commentator.say('fall', self.fall_time)
        self.state = 'GETUP'
        self.arm_pose = None
        self.log(f'FALL {fall}', force=True)
        self.fall_side = fall
        if self.motion:
            self.motion.stop()
        self.motion = None
        self.relax()
        self.getup_phase = 'SETTLE'
        self.phase_start = self.getTime()

    def relax(self):
        for side in 'LR':
            for joint, value in RELAX.items():
                mirrored = -value if side == 'R' and ('Roll' in joint or joint == 'ElbowYaw') else value
                self.getDevice(side + joint).setPosition(mirrored)
        for m in self.head:
            m.setPosition(0)

    def upright(self, threshold=8.0):
        return self.imu.acc_avg[2] > threshold

    def get_up(self):
        t = self.getTime()
        elapsed = t - self.phase_start
        fall = self.imu.fall_state()
        if self.getup_phase == 'SETTLE':
            still = np.linalg.norm(self.imu.gyro_values) < 0.8
            if elapsed < 0.3 or (not still and elapsed < 1.0):
                return
            if fall in ('left', 'right'):
                # lying on a side: push with the arm under the body to roll onto the back
                if fall == 'right':
                    self.arms['R'][1].setPosition(-1.2)
                else:
                    self.arms['L'][1].setPosition(1.2)
                self.getup_phase, self.phase_start = 'SIDE', t
                self.log(f'roll from side ({fall})', force=True)
                return
            if fall is None and self.imu.acc_avg[2] < -5:
                # upside down (head stand on the head and forearms): bring the arms along the body to fall out
                for s in 'LR':
                    self.arms[s][0].setPosition(1.5)
                self.getup_phase, self.phase_start = 'SIDE', t
                self.log('upside down: dropping the arms', force=True)
                return
            ay = self.imu.acc_avg[1]
            if fall == 'back' and abs(ay) > 3.0 and t - self.fall_time < 2.5:
                # on the back but rolled to a side: GetUpBack fails from there, push with the lower arm
                if ay < 0:
                    self.arms['L'][1].setPosition(1.2)
                else:
                    self.arms['R'][1].setPosition(-1.2)
                self.getup_phase, self.phase_start = 'FLATTEN', t
                self.log(f'flatten (ay={ay:+.1f})', force=True)
                return
            if fall == 'front':
                self.play(os.environ.get('FRONT_MOTION', 'GetUpFront'))
            elif fall == 'back':
                self.play('GetUpBack')
            else:
                self.play('Stand')
            self.getup_phase = 'MOTION'
            self.log(f'play {self.motion_name()} ({fall})', force=True)
        elif self.getup_phase == 'FLATTEN':
            if elapsed > 0.8:
                self.relax()
                self.getup_phase, self.phase_start = 'SETTLE', t
        elif self.getup_phase == 'SIDE':
            if elapsed > 1.5 or fall in ('front', 'back'):
                self.start_get_up(fall or self.fall_side)
        elif self.getup_phase == 'MOTION':
            if not self.motion_over():
                return
            if self.motion is self.motions['Stand']:
                if self.upright():
                    self.motion = None
                    self.state = 'RUN'
                    self.recovered_at = t
                    self.strategist.restart()
                    self.set_arms('walk')
                    self.log('back on feet', force=True)
                    self.commentator.say('getup', t)
                else:
                    self.start_get_up(fall)
            elif self.upright(7.0):
                self.play('Stand')
            else:
                self.start_get_up(fall)

    def motion_over(self):
        # Motion.isOver() turns true too early in recent Webots versions: use the motion duration
        return self.getTime() - self.motion_started >= self.motion.getDuration() / 1000.0 + 0.05

    def motion_name(self):
        for k, v in self.motions.items():
            if v is self.motion:
                return k
        return None

    # ------------------------------------------------------------------ fighting
    def situation(self, t, opp):
        """What the language model gets to know, from the robot's own sensors only."""
        return {'visible': opp is not None, 'lying': opp is not None and opp.lying,
                'distance': opp.distance if opp else self.last_distance,
                'bearing': opp.bearing if opp else self.last_bearing,
                'border': self.border[0], 'recent_falls': sum(t - f < 30 for f in self.fall_times),
                'since_up': t - self.recovered_at, 'opp_downs': self.opp_downs}

    def fight(self):
        t = self.getTime()
        opp = self.opponent if t - self.last_seen < 0.3 else None
        b_center, b_left, b_right = self.border
        # while our own torso is tilted the camera view is unreliable: a standing opponent then looks
        # like a lying one (seen tilted), and stopping in that situation completes our own fall
        tilted = abs(self.imu.pitch) > TILTED or abs(self.imu.roll) > TILTED
        if opp is not None and opp.lying and tilted:
            opp.lying = False
        if opp is not None:
            self.opp_downs += opp.lying and not self.opp_was_lying
            self.opp_was_lying = opp.lying
        strategy, decided = self.strategist.decide(t, self.situation(t, opp))
        if decided:
            p = self.strategist.probs
            self.comment(f'[karar {t:5.1f}s] {strategy}' + ('' if p is None else f' (%{100 * p.max():.0f})'))
        # walk gently for a moment after getting up
        self.amp_cap = 0.5 if t - self.recovered_at < 1.5 else 1.0
        self.gait.lean = 0.0
        # brace reflex: tipping backwards (typically pushed back by the opponent) -> stop pushing,
        # arms forward/down and hips over the toes until the torso is upright again
        if self.imu.pitch < -BRACE_PITCH:
            self.brace_until = t + 0.4
        if t < self.brace_until:
            self.set_arms('brace')
            self.gait.lean = -self.gait.max_shift
            if BRACE_MODE == 'stand':
                self.gait.stand()
            else:
                self.walk(0.3)
            self.log('BRACE')
            return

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
            # border right ahead: turn in place away from it (walking backwards makes the robot fall)
            self.set_arms('walk')
            self.walk(1.0, radius=-0.05 * self.avoid_dir)
            self.log(f'TURNAWAY dir={self.avoid_dir} border={self._fmt(self.border)}')
            if t + 0.05 >= self.backoff_until:
                self.avoid_until = t + 1.0
            return
        if b_center is not None and b_center < 0.5 and not in_contact and not pushing and t > 2.0:
            self.avoid_until = max(self.avoid_until, t + 0.5)
            self.avoid_dir = 1 if (b_left or 9) > (b_right or 9) else -1
        if t < self.avoid_until:
            self.set_arms('walk')
            self.walk(1.0, radius=-0.05 * self.avoid_dir)
            self.log(f'AVOID dir={self.avoid_dir} border={self._fmt(self.border)}')
            return

        # 2. opponent not visible: turn on the spot towards where it was last seen
        if opp is None:
            self.set_arms('walk')
            if t - self.last_seen > 0.6:
                direction = 1 if self.last_bearing >= 0 else -1
                self.walk(1.0, radius=-0.05 * direction)
                self.log(f'SEARCH dir={direction}')
            else:
                self.walk(0.5)
                self.log('LOST briefly')
            return

        # 3. opponent lying on the ground: stand still (the referee counts it out as long as our head is
        #    higher), only turn to keep it in view when it is far
        if opp.lying:
            self.commentator.say('opp_down', t)
            self.set_arms('walk')
            if opp.distance > 0.6 and abs(opp.bearing) > 0.5:
                self.walk(0.5, radius=self._steer(opp.bearing))
                self.log(f'DOWN turn {opp}')
            else:
                self.gait.stand()
                self.log(f'DOWN hold {opp}')
            return

        # 4. standing opponent: the strategy chosen by the language model
        radius = self._steer(opp.bearing)
        close = opp.distance < 0.55
        self.set_arms('push' if close else 'walk')
        if close:
            self.gait.lean = PUSH_LEAN
            self.commentator.say('push', t)
        if strategy == 'bekle' and abs(opp.bearing) < 0.5:
            self.gait.lean = 2 * PUSH_LEAN  # planted feet, weight forward: let the opponent run into us
            self.gait.stand()
        elif strategy == 'yavas':
            self.walk(0.6, radius=radius)
        elif strategy == 'dolan' and not close and abs(opp.bearing) < 0.5:
            # diagonal steps around the opponent while turning towards it
            self.walk(1.0, radius=radius, heading=math.copysign(math.pi / 4, opp.bearing))
        else:  # saldir
            self.walk(1.0, radius=radius)
        self.log(f'{"PUSH" if close else "CHASE"} {strategy} {opp} border={self._fmt(self.border)}')

    def walk(self, amplitude, radius=None, heading=0.0):
        self.gait.walk(min(amplitude, self.amp_cap), radius=radius, heading=heading)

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
try:
    wrestler.run()
except Exception:
    if wrestler.log_file:  # local tests: Webots does not forward the controller output to its log
        import traceback
        wrestler.log_file.write(traceback.format_exc())
        wrestler.log_file.flush()
    raise
