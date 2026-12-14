import os, sys, time
with open('C:/Users/omeri/AppData/Local/Temp/webots_probe.txt', 'a') as f:
    f.write(f'{time.time()} probe started cwd={os.getcwd()!r} argv={sys.argv}\n')
from controller import Supervisor
r = Supervisor()
with open('C:/Users/omeri/AppData/Local/Temp/webots_probe.txt', 'a') as f:
    f.write(f'connected name={r.getName()}\n')
n = 0
while r.step(10) != -1:
    n += 1
    if n % 500 == 0:
        with open('C:/Users/omeri/AppData/Local/Temp/webots_probe.txt', 'a') as f:
            f.write(f'sim t={r.getTime():.1f}\n')
