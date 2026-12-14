import os
from controller import Robot, Motion
r = Robot(); ts = int(r.getBasicTimeStep())
m = Motion('../motions/GetUpBack.motion')
out = open(os.path.join('..', '..', 'tools', 'results', 'motion_test.log'), 'w')
out.write(f'valid={m.isValid()} duration={m.getDuration()}\n')
n = 0
while r.step(ts) != -1:
    n += 1
    if n == 50:
        m.setTime(0); m.play(); out.write('play\n')
    if n % 10 == 0:
        out.write(f'{r.getTime():.2f} time={m.getTime()} over={m.isOver()}\n')
    if n > 700: break
out.close()
