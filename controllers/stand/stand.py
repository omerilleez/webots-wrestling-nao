"""Debug controller: does nothing (robot keeps its initial standing pose)."""
from controller import Robot
r = Robot()
while r.step(int(r.getBasicTimeStep())) != -1:
    pass
