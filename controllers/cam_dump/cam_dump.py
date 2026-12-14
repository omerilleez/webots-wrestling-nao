"""Debug controller: stands still and saves camera images to tools/results/cam/."""
import os
import numpy as np
import cv2
from controller import Robot

r = Robot()
ts = int(r.getBasicTimeStep())
cams = {n: r.getDevice(n) for n in ('CameraTop', 'CameraBottom')}
for c in cams.values():
    c.enable(ts * 4)
out = os.path.join('..', '..', 'tools', 'results', 'cam')
os.makedirs(out, exist_ok=True)
name = os.environ.get('WRESTLING_TAG', r.getName())
pitch = float(os.environ.get('CAM_HEAD_PITCH', '0'))
r.getDevice('HeadPitch').setPosition(pitch)
times = [float(x) for x in os.environ.get('CAM_TIMES', '1.0').split(',')]
while r.step(ts) != -1:
    t = r.getTime()
    if times and t >= times[0]:
        for n, c in cams.items():
            img = np.frombuffer(c.getImage(), np.uint8).reshape((c.getHeight(), c.getWidth(), 4))
            cv2.imwrite(os.path.join(out, f'{name}_{n}_{times[0]:04.1f}.png'), img[:, :, :3])
        times.pop(0)
