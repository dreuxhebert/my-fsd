import math
import numpy as np
import torch
from driver.model import Brain, TOP, BOTTOM, FAR
from paths import MODELS

WHEELBASE = 2.9      # meters between the front and back wheels
MAX_ANGLE = 1.22     # how far the front wheels turn, in radians

def aim(spot):
    """Steering that takes the car through one point (meters ahead, meters right)."""
    x, y = spot[0] + WHEELBASE / 2, spot[1]       # measured from the back wheels
    wheels = math.atan2(2 * WHEELBASE * math.sin(math.atan2(y, x)), math.hypot(x, y))
    return max(-1.0, min(1.0, wheels / MAX_ANGLE))

def follow_path(path, speed):
    """Turn a predicted path into (steering, target speed).

    path: 4 points at 0.5, 1, 1.5 and 2 seconds, each (meters ahead, meters right).
    """
    target_speed = float(np.hypot(*(path[1] - path[0])) / 0.5)
    if target_speed < 0.6:
        target_speed = 0.0

    # Aim at a point further away when going faster, measured from the back wheels
    reach = max(5.0, speed * 1.0)
    points = np.vstack([[0.0, 0.0], path]) + [WHEELBASE / 2, 0.0]
    far = np.hypot(points[:, 0], points[:, 1])
    if far[-1] < 3.0:
        return None, target_speed            # barely moving, so don't touch the wheel
    reach = min(reach, far[-1])
    spot = [np.interp(reach, far, points[:, 0]) - WHEELBASE / 2, np.interp(reach, far, points[:, 1])]
    return aim(spot), target_speed

def pedals(target_speed, speed):
    """Turn a target speed into (gas, brake)."""
    gas = min(0.7, (target_speed - speed) * 0.4) if speed < target_speed and target_speed > 0.5 else 0.0
    brake = min(1.0, (speed - target_speed) * 0.35) if speed > target_speed + 0.3 else 0.0
    if target_speed < 0.5:
        brake = max(brake, 0.5)
    return gas, brake

class Pilot:
    """Loads a trained network and turns what it sees into driving."""

    def __init__(self, file=MODELS / "brain.pt"):
        self.size = (400, 240)
        self.car = self.red = None      # what the camera noticed: distance in meters, or None
        self.sure = {"car": 0.0, "red": 0.0}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.brain = Brain(ready_made=False)
        self.brain.load_state_dict(torch.load(file, map_location=self.device))
        self.brain.to(self.device).eval()
        self.steer = 0.0

    def drive(self, picture, speed, command, smooth):
        """Returns (steering, target speed, predicted path)."""
        x = torch.from_numpy(picture[TOP:BOTTOM].copy()).permute(2, 0, 1)[None].to(self.device)
        now = torch.tensor([speed], dtype=torch.float32, device=self.device)
        order = torch.tensor([command], device=self.device)
        with torch.no_grad():
            path, notice = self.brain(x, now, order)
        path = path[0].float().cpu().numpy()
        self.notice(notice[0].float().cpu())
        want, target_speed = follow_path(path, speed)
        if want is not None:
            self.steer += (want - self.steer) * smooth
        return self.steer, target_speed, path

    def notice(self, answer):
        """Is there a car or a red light? Averaged over a few frames so it doesn't flicker."""
        for name, i in (("car", 0), ("red", 2)):
            self.sure[name] += (float(torch.sigmoid(answer[i])) - self.sure[name]) * 0.35
        self.car = max(0.0, float(answer[1]) * FAR) if self.sure["car"] > 0.5 else None
        self.red = max(0.0, float(answer[3]) * FAR) if self.sure["red"] > 0.5 else None