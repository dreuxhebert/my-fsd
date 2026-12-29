"""Jaywalk agent: the camera network drives from cameras, speed and the route. No privileged truth.

python -m car.watch
From a jaywalk checkout:  uv run jaywalk sim nyc/quiet_street --agent <this repo>/driver/agent.py:Driver
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from car.cameras import CAMERAS, NAMES
from driver.labels import command_of
from driver.pilot import Pilot, pedals
from paths import MODELS, use_jaywalk

use_jaywalk()
from jaywalk import Agent, Control

SMOOTH = 1 - (1 - 0.25) ** (60 / 10)     # steering smoothing at 10 Hz, same feel as the old cockpit


class Driver(Agent):
    """Cameras, speed and route in; steering and pedals out."""
    subscribe = ["images", "speed", "route"]
    cameras = CAMERAS
    hz = 10

    def setup(self):
        self.pilot = Pilot(MODELS / "brain.pt") if (MODELS / "brain.pt").exists() else None
        if self.pilot is None:
            raise SystemExit("no models/jaywalk/brain.pt yet. Record with python -m coach.record, then python -m driver.train --fresh")

    def reset(self, info):
        self.plan = None            # the last predicted path, for the watch window
        if self.pilot:
            self.pilot.steer = 0.0
            self.pilot.sure = {"car": 0.0, "red": 0.0}

    def act(self, seen):
        pictures = {name: np.array(seen.images[name], copy=True) for name in NAMES}
        command = command_of(seen.route)
        steer, target_speed, self.plan = self.pilot.drive(pictures, seen.speed, command, SMOOTH)
        gas, brake = pedals(target_speed, seen.speed)
        return Control(steer=float(steer), gas=float(gas), brake=float(brake))
