"""Walking gait (ellipsoid foot path + inverse kinematics) and a light IMU filter.

Derived from utils/ellipsoid_gait_generator.py, with these changes:
- the body roll used by the balance reflex is estimated once per control step
  (the original updated its Madgwick filter twice per step, integrating the gyro twice);
- forward/sideways/backward walking, arcs and in-place turns through one `walk()` call;
- tunable step period / height / amplitude.
"""

import math
import numpy as np
from utils.kinematics import Kinematics

LEG_JOINTS = ['HipYawPitch', 'HipRoll', 'HipPitch', 'KneePitch', 'AnklePitch', 'AnkleRoll']


class Imu:
    """Complementary filter on accelerometer + gyro. Angles in rad, robot frame (x forward, z up)."""

    def __init__(self, robot, time_step):
        self.acc = robot.getDevice('accelerometer')
        self.gyro = robot.getDevice('gyro')
        self.acc.enable(time_step)
        self.gyro.enable(time_step)
        self.dt = time_step / 1000.0
        self.roll = self.pitch = self.yaw = 0.0
        self.acc_avg = np.array([0.0, 0.0, 9.81])
        self.gyro_values = np.zeros(3)

    def update(self):
        a = self.acc.getValues()
        g = self.gyro.getValues()
        if a is None or g is None or any(math.isnan(v) for v in a):
            return
        # the accelerometer is mounted rotated by 180 deg around x in the NAO
        ax, ay, az = a[0], -a[1], -a[2]
        self.acc_avg = 0.9 * self.acc_avg + 0.1 * np.array([ax, ay, az])
        self.gyro_values = np.array(g)
        roll_acc = math.atan2(ay, az)
        pitch_acc = math.atan2(-ax, math.hypot(ay, az))
        k = 0.98
        self.roll = k * (self.roll + g[0] * self.dt) + (1 - k) * roll_acc
        self.pitch = k * (self.pitch + g[1] * self.dt) + (1 - k) * pitch_acc
        self.yaw += g[2] * self.dt

    def fall_state(self):
        """None, 'front', 'back', 'left' or 'right' from the averaged gravity direction."""
        ax, ay, az = self.acc_avg
        if az > 5.5:
            return None
        if ax < -6:  # the measured "up" points backwards in the body frame -> lying on the face
            return 'front'
        if ax > 6:
            return 'back'
        if ay > 6:
            return 'right'
        if ay < -6:
            return 'left'
        return None


class Gait:
    MAX_STEP_FRONT = 0.045
    MAX_STEP_SIDE = 0.016
    MIN_Z = -0.327

    def __init__(self, robot, time_step, imu):
        self.robot = robot
        self.imu = imu
        self.kinematics = Kinematics()
        self.motors = {}
        for side in 'LR':
            self.motors[side] = [robot.getDevice(side + j) for j in LEG_JOINTS]
        self.fsr = {'L': robot.getDevice('LFsr'), 'R': robot.getDevice('RFsr')}
        for s in self.fsr.values():
            s.enable(time_step)
        self.theta = 0.0
        self.roll_reflex_factor = 4e-2
        self.force_reflex_factor = 1e-2 / (5.305 * 9.81)
        self.robot_height_offset = 0.31
        self.lateral_leg_offset = 0.05
        self.step_period = 0.4
        self.step_height = 0.04
        self.step_penetration = 0.005
        self.in_place_step_length = 0.02
        self.radius_calibration = 0.93
        self.amplitude = 1.0
        self.phase_time = 0.0
        self.last_time = None
        # sagittal balance: feet are shifted along x by lean + pitch_gain * torso pitch (m, m/rad)
        self.lean = 0.0
        self.pitch_gain = 0.0
        self.max_shift = 0.03

    def _x_shift(self):
        return float(np.clip(self.lean + self.pitch_gain * self.imu.pitch, -self.max_shift, self.max_shift))

    def stand(self):
        """Both feet on the ground in the walking crouch (no stepping), with the balance shift."""
        self.last_time = None  # the step phase does not advance while standing
        dx = self._x_shift()
        for side, is_left in (('R', False), ('L', True)):
            y = (1 if is_left else -1) * self.lateral_leg_offset
            cmds = self.kinematics.inverse_leg(dx * 1e3, y * 1e3, -self.robot_height_offset * 1e3, 0, 0, 0,
                                               is_left=is_left)
            for c, m in zip(cmds, self.motors[side]):
                m.setPosition(c)

    def update_theta(self):
        t = self.robot.getTime()
        if self.last_time is not None:
            self.phase_time += t - self.last_time
        self.last_time = t
        self.theta = -(2 * np.pi * self.phase_time / self.step_period) % (2 * np.pi) - np.pi

    def walk(self, amplitude=1.0, radius=None, heading=0.0):
        """amplitude in [0, 1]; radius > 0 turns right, < 0 turns left, |radius| <= 0.1 turns in place
        (sign gives the direction); heading 0 = forward, pi = backward, +pi/2 = left."""
        self.update_theta()
        self.amplitude = float(np.clip(amplitude, 0.0, 1.0))
        if radius is None:
            radius = 1e3
        roll = self.imu.roll
        dx = self._x_shift()
        for side, is_left in (('R', False), ('L', True)):
            x, y, z, yaw = self._leg_position(is_left, radius, heading, roll)
            cmds = self.kinematics.inverse_leg((x + dx) * 1e3, y * 1e3, z * 1e3, 0, 0, yaw, is_left=is_left)
            for c, m in zip(cmds, self.motors[side]):
                m.setPosition(c)

    def _step_length(self, heading):
        h = abs(heading)
        if h > np.pi / 2:
            h = np.pi - h
        f = h / (np.pi / 2)
        return (self.MAX_STEP_FRONT * (1 - f) + self.MAX_STEP_SIDE * f) * self.amplitude

    def _leg_position(self, is_left, radius, heading, roll):
        factor = -1 if is_left else 1
        radius *= self.radius_calibration
        lat = self.lateral_leg_offset
        if abs(radius) > 0.1:
            amp = self._step_length(heading) * (radius - factor * lat) / radius
            x = factor * amp * np.cos(self.theta)
            yaw = -x / (radius - factor * lat)
            y = -(1 - np.cos(yaw)) * (radius - factor * lat)
            if heading != 0:
                x, y = x * np.cos(heading) - y * np.sin(heading), x * np.sin(heading) + y * np.cos(heading)
        else:
            rotate_right = -1 if radius > 0 else 1
            turning_radius = -2 * lat
            amp = self.in_place_step_length * max(self.amplitude, 0.5) \
                * (turning_radius * rotate_right - factor * lat) / turning_radius * rotate_right
            x = factor * amp * np.cos(self.theta)
            yaw = -x / (turning_radius * rotate_right - factor * lat)
            y = -(1 - np.cos(yaw)) * (turning_radius * rotate_right - factor * lat)
        y += -factor * lat
        # foot height along the ellipse + vestibulospinal reflex + extensor reflex
        amp_z = self.step_penetration if factor * self.theta < 0 else self.step_height
        amp_z += factor * roll * self.roll_reflex_factor
        f = self.fsr['L' if is_left else 'R'].getValues()
        force = math.sqrt(f[0] ** 2 + f[1] ** 2 + f[2] ** 2) if f else 0.0
        if force > 5:
            amp_z += self.force_reflex_factor * force
        z = factor * amp_z * np.sin(self.theta) - self.robot_height_offset
        return x, y, max(z, self.MIN_Z), yaw
