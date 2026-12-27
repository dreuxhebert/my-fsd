"""Turns the camera network's predicted path into steering (pure pursuit) and pedals.
Imported by driver.agent, exam.test and car.watch.
"""
import math
import numpy as np
import torch
from driver.model import Brain, FAR, views
from paths import MODELS

WHEELBASE = 2.9      # m
MAX_ANGLE = 0.62     # rad, front-wheel angle at full lock in jaywalk (CARLA was 1.22)

def aim(spot):
    """Pure-pursuit steering through one point (m ahead, m right)."""
    x, y = spot[0] + WHEELBASE / 2, spot[1]       # rear-axle frame
    wheels = math.atan2(2 * WHEELBASE * math.sin(math.atan2(y, x)), math.hypot(x, y))
    return max(-1.0, min(1.0, wheels / MAX_ANGLE))

def follow_path(path, speed):
    """Predicted path -> (steering, or None to hold the wheel; target speed).

    path: 4 (m ahead, m right) points at 0.5, 1, 1.5 and 2 s.
    """
    target_speed = float(np.hypot(*(path[1] - path[0])) / 0.5)
    if target_speed < 0.6:
        target_speed = 0.0

    # lookahead grows with speed (min 5 m)
    reach = max(5.0, speed * 1.0)
    points = np.vstack([[0.0, 0.0], path]) + [WHEELBASE / 2, 0.0]
    far = np.hypot(points[:, 0], points[:, 1])
    if far[-1] < 3.0:
        return None, target_speed            # path too short to steer from reliably
    reach = min(reach, far[-1])
    spot = [np.interp(reach, far, points[:, 0]) - WHEELBASE / 2, np.interp(reach, far, points[:, 1])]
    return aim(spot), target_speed

def pedals(target_speed, speed):
    """Proportional (gas, brake) toward a target speed; holds the brake when stopping."""
    gas = min(0.7, (target_speed - speed) * 0.4) if speed < target_speed and target_speed > 0.5 else 0.0
    brake = min(1.0, (speed - target_speed) * 0.35) if speed > target_speed + 0.3 else 0.0
    if target_speed < 0.5:
        brake = max(brake, 0.5)
    return gas, brake

class Pilot:
    """Runs a trained Brain: camera images, speed and command -> steering, target speed, path."""

    def __init__(self, file=MODELS / "brain.pt"):
        self.car = self.red = None      # detected distance in m, or None
        self.sure = {"car": 0.0, "red": 0.0}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.brain = Brain(ready_made=False)
        try:
            self.brain.load_state_dict(torch.load(file, map_location=self.device))
        except RuntimeError:
            raise SystemExit("models/jaywalk/brain.pt does not match this camera rig. Run python -m driver.train --fresh first.")
        self.brain.to(self.device).eval()
        self.steer = 0.0

    def drive(self, pictures, speed, command, smooth):
        """pictures: RGB by camera name, native rig sizes. Returns (steering, target speed, predicted path)."""
        x = torch.from_numpy(views(pictures))[None].to(self.device)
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
        """Car / red-light detections, smoothed over frames (EMA) to avoid flicker."""
        for name, i in (("car", 0), ("red", 2)):
            self.sure[name] += (float(torch.sigmoid(answer[i])) - self.sure[name]) * 0.35
        self.car = max(0.0, float(answer[1]) * FAR) if self.sure["car"] > 0.5 else None
        self.red = max(0.0, float(answer[3]) * FAR) if self.sure["red"] > 0.5 else None