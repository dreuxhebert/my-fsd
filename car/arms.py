"""The driver you see in first person: a simple cartoon guy with his hands on the Tesla's own steering wheel.
Used by car.cockpit. Only touches the view on your monitor, never the 4 driving cameras or the recordings.

Your head only turns, it never moves, so he is rendered in 3D once at startup (on the graphics card) and that
picture is then rotated to match where you look. CARLA's wheel doesn't turn, so the hands stay put and only the
arms move a little with the steering. All points are (m ahead, m right, m down) from the driver's eyes.
"""
import math
import zipfile
import zlib
from pathlib import Path
import cv2
import numpy as np
import torch
from paths import MODELS

# colors, RGB
SKIN = (255, 206, 176)
SHIRT = (46, 84, 146)
PANTS = (52, 54, 62)
SHOES = (30, 30, 33)

# the real wheel, measured with a depth camera from cockpit.SEAT
CENTER = np.array([0.911, -0.046, 0.4115])
BACK = np.array([-0.968, 0.0, -0.252])       # out of the wheel, toward the driver
UP = np.array([0.252, 0.0, -0.968])
RIGHT = np.array([0.0, 1.0, 0.0])
THICK = 0.028                                # radius of the rim itself
AROUND = [-90, -75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75, 90]     # it isn't quite round: outer radius by angle
OUTER = [0.211, 0.216, 0.232, 0.2395, 0.2385, 0.2345, 0.2265, 0.227, 0.2285, 0.2275, 0.224, 0.2215, 0.221]
SEAT_TOP = 0.67                              # m below the eyes

GRIP = 30                # hands sit this many degrees above 3 and 9 o'clock
POSES = np.linspace(-0.7, 0.7, 7)            # steering amounts he is rendered at, blended in between
PITCH, ZOOM, HALF = -55.0, 600, 1.28         # the stored picture: where it points, pixels per unit, half its width


def on_rim(side, along, turn, out):
    """A point around the rim at one hand. along: m toward 12 o'clock, turn: degrees around the tube
    (0 faces the driver, 90 outside, 180 far side), out: m from the middle of the tube."""
    angle = math.radians(GRIP) + along / 0.2
    r = np.interp(math.degrees(angle), AROUND, OUTER) - THICK
    outward = side * math.cos(angle) * RIGHT + math.sin(angle) * UP
    t = math.radians(turn)
    return CENTER + (r + out * math.sin(t)) * outward + out * math.cos(t) * BACK


def body(steer):
    """The driver as rounded sticks: {part: [(from, to, radius, radius)]}."""
    parts = {"fingers": [], "hand": [], "shirt": [], "pants": [], "shoes": []}
    for side in (-1, 1):
        elbow = np.array([0.42, side * 0.235 - 0.02 + steer * 0.03, 0.56 + side * steer * 0.05])
        shoulder = np.array([0.02, side * 0.25, 0.38])
        palm = on_rim(side, -0.004, 32, 0.056)
        toward = (elbow - palm) / np.linalg.norm(elbow - palm)
        wrist = palm + toward * 0.085 + [0, 0, 0.004]

        for n, along in enumerate((0.035, 0.0115, -0.0115, -0.034)):
            size = (0.0118, 0.0122, 0.0118, 0.0105)[n]
            chain = [on_rim(side, along, turn, out) for turn, out in
                     ((48, 0.052), (88, 0.043), (130, 0.040), (180, 0.039), (225, 0.039))]
            for a, b in zip(chain, chain[1:]):
                parts["fingers"].append((a, b, size, size))
            parts["hand"].append((chain[0], wrist, 0.0135, 0.021))     # back of the hand
        thumb = [wrist + toward * -0.025, on_rim(side, 0.012, -12, 0.052), on_rim(side, 0.040, -22, 0.042),
                 on_rim(side, 0.062, -24, 0.040)]
        for a, b, r, q in zip(thumb, thumb[1:], (0.019, 0.0155, 0.0128), (0.0155, 0.0128, 0.0115)):
            parts["fingers" if r < 0.019 else "hand"].append((a, b, r, q))
        parts["hand"].append((wrist, elbow, 0.0235, 0.036))

        cuff = wrist + toward * 0.045
        parts["shirt"] += [(cuff, cuff + toward * 0.012, 0.0345, 0.0345), (cuff, elbow, 0.0315, 0.046),
                           (elbow, shoulder, 0.046, 0.058)]
        hip, knee = np.array([0.0, side * 0.10 - 0.03, 0.60]), np.array([0.60, side * 0.135 - 0.04, 0.585])
        ankle = np.array([0.93, side * 0.12 - 0.04, 0.88])
        parts["pants"] += [(hip, knee, 0.082, 0.062), (knee, ankle, 0.062, 0.045)]
        parts["shoes"].append((ankle + [0.0, 0, 0.03], ankle + [0.13, 0, 0.0], 0.042, 0.036))
    return parts


class Shape:
    """Distance from points to the driver and to the car parts around him."""

    def __init__(self, parts, device):
        self.device = device
        self.parts = {k: [torch.tensor(np.array(c), dtype=torch.float32, device=device) for c in zip(*v)]
                      for k, v in parts.items()}
        self.paint = torch.tensor([SKIN, SHIRT, PANTS, SHOES], dtype=torch.float32, device=device)
        self.center, self.right, self.up, self.back = (
            torch.tensor(v, dtype=torch.float32, device=device) for v in (CENTER, RIGHT, UP, BACK))
        self.reach = torch.tensor(np.interp(np.arange(-90, 91), AROUND, OUTER) - THICK, dtype=torch.float32, device=device)

    def sticks(self, p, name, blend):
        a, b, ra, rb = self.parts[name]
        ab, ap = b - a, p[:, None] - a
        h = ((ap * ab).sum(2) / (ab * ab).sum(1)).clamp(0, 1)
        d = (ap - h[..., None] * ab).norm(dim=2) - (ra + (rb - ra) * h)
        return -blend * torch.logsumexp(-d / blend, 1)      # smooth union

    def driver(self, p):
        """Distances to skin, shirt, pants, shoes."""
        fingers, hand = self.sticks(p, "fingers", 0.0012), self.sticks(p, "hand", 0.006)
        skin = -0.004 * torch.logaddexp(-fingers / 0.004, -hand / 0.004)
        return torch.stack([skin, self.sticks(p, "shirt", 0.004), self.sticks(p, "pants", 0.012),
                            self.sticks(p, "shoes", 0.01)], 1)

    def car(self, p):
        """Distance to the rim, the middle of the wheel and the seat."""
        q = p - self.center
        x, y, z = q @ self.right, q @ self.up, q @ self.back
        flat = torch.hypot(x, y)
        angle = torch.rad2deg(torch.asin((y / flat.clamp(min=1e-6)).clamp(-1, 1)))      # same on the left and right
        rim = torch.hypot(flat - self.reach[(angle + 90).round().long()], z) - THICK
        box = torch.stack([x.abs() - 0.10, y.abs() - 0.045, (z - 0.015).abs() - 0.012], 1)
        hub = box.clamp(min=0).norm(dim=1) + box.max(1).values.clamp(max=0) - 0.006
        seat = torch.stack([p[:, 0] - 0.57, (p[:, 1] + 0.035).abs() - 0.2, SEAT_TOP - p[:, 2]], 1)
        seat = seat.clamp(min=0).norm(dim=1) + seat.max(1).values.clamp(max=0)
        return torch.minimum(torch.minimum(rim, hub), seat)


def trace(shape, rays):
    """Color and opacity seen along each ray from the eyes. Where the car is hit first: just the driver's shadow."""
    far = torch.full((len(rays),), 0.12, device=rays.device)
    going = torch.arange(len(rays), device=rays.device)
    for _ in range(70):
        p = rays[going] * far[going, None]
        d = torch.minimum(shape.driver(p).min(1).values, shape.car(p))
        far[going] = (far[going] + d.clamp(min=0) * 0.9).clamp(max=2.0)
        going = going[(d > 0.0004) & (far[going] < 2.0)]
        if not len(going):
            break
    p = rays * far[:, None]
    skin_to_shoes, car = shape.driver(p), shape.car(p)
    near, part = skin_to_shoes.min(1)
    hit = (near < 0.002) & (near <= car) & (far < 1.9)
    on_car = (car < 0.002) & ~hit & (far < 1.9)

    e = 0.0008
    corners = torch.tensor([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], dtype=torch.float32, device=rays.device)
    n = sum(c * shape.driver(p + c * e).min(1).values[:, None] for c in corners)
    n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-6)
    open_air = 1.0        # corners and places close to the wheel get less light
    for step, weight in ((0.008, 0.45), (0.022, 0.35), (0.05, 0.25)):
        q = p + n * step
        d = torch.minimum(shape.driver(q).min(1).values, shape.car(q))
        open_air = open_air - weight * (1 - d / step).clamp(0, 1)
    window = torch.tensor([0.62, -0.28, -0.73], device=rays.device)      # daylight through the windshield
    light = 0.40 + 0.22 * (0.5 - 0.5 * n[:, 2]) + 0.50 * ((n @ window) * 0.75 + 0.25).clamp(min=0)
    color = shape.paint[part] * (light * open_air.clamp(min=0.25))[:, None]
    shadow = 0.6 * torch.exp(-near.clamp(min=0) / 0.016)
    alpha = torch.where(hit, 1.0, torch.where(on_car, shadow, 0.0))
    return torch.cat([color * hit[:, None], alpha[:, None] * 255], 1).clamp(0, 255)


def turned(look, tilt):
    """Rows: the camera's forward, right and down directions."""
    y, t = math.radians(look), math.radians(tilt)
    return np.array([[math.cos(t) * math.cos(y), math.cos(t) * math.sin(y), -math.sin(t)],
                     [-math.sin(y), math.cos(y), 0.0],
                     [math.sin(t) * math.cos(y), math.sin(t) * math.sin(y), math.cos(t)]])


def render(steer, device):
    """One pose as an RGBA picture (color already multiplied by opacity)."""
    shape = Shape(body(steer), device)
    axes = torch.tensor(turned(0, PITCH), dtype=torch.float32, device=device)
    size = int(2 * HALF * ZOOM)

    def look_along(count, chosen=None):
        spots = torch.arange(count * count, device=device) if chosen is None else chosen
        u = ((spots % count) + 0.5) / count * 2 * HALF - HALF
        v = ((spots // count) + 0.5) / count * 2 * HALF - HALF
        rays = axes[0] + u[:, None] * axes[1] + v[:, None] * axes[2]
        rays = rays / rays.norm(dim=1, keepdim=True)
        return torch.cat([trace(shape, r) for r in rays.split(150000)])

    with torch.no_grad():
        # rough picture to find him, then every pixel there, then 4 rays per pixel along the edges only
        pool = torch.nn.functional.max_pool2d
        rough = look_along(size // 8)[:, 3].reshape(1, 1, size // 8, -1)
        busy = pool((rough > 2).float(), 3, 1, 1)
        busy = torch.nn.functional.interpolate(busy, size=(size, size)).flatten().nonzero()[:, 0]
        picture = torch.zeros(size * size, 4, device=device)
        picture[busy] = look_along(size, busy)
        flat = picture.T.reshape(1, 4, size, size)
        edges = ((pool(flat, 3, 1, 1) + pool(-flat, 3, 1, 1)).amax(1) > 14).flatten().nonzero()[:, 0]
        corner = (edges // size) * 2 * size * 2 + (edges % size) * 2
        four = torch.stack([corner, corner + 1, corner + size * 2, corner + size * 2 + 1], 1).flatten()
        picture[edges] = look_along(size * 2, four).reshape(-1, 4, 4).mean(1)
        return picture.reshape(size, size, 4).round().byte().cpu().numpy()


def build():
    """Render every pose, or load them from last time. Changing anything in this file renders them again."""
    saved = MODELS / "driver_look.npz"
    version = zlib.crc32(Path(__file__).read_bytes())
    try:
        with np.load(saved) as f:
            if int(f["version"]) == version:
                return list(f["pictures"])
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        pass
    print("drawing the driver, about 20 seconds (only the first time)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pictures = [render(s, device) for s in POSES]
    if device == "cuda":
        torch.cuda.empty_cache()     # CARLA needs the memory more
    np.savez_compressed(saved, version=version, pictures=np.stack(pictures))
    return pictures


PICTURES = build()


def draw_driver(frame, steer, look, tilt):
    """Draw the driver onto an RGB picture. steer: -1 (left) to 1 (right)."""
    high, wide = frame.shape[:2]
    # screen pixel -> direction -> pixel in the stored picture
    screen = np.array([[0, 0, 1], [2 / wide, 0, (1 - wide) / wide], [0, 2 / wide, (1 - high) / wide]])     # 90 degree view
    way = turned(0, PITCH) @ turned(look, tilt).T @ screen
    middle = HALF * ZOOM - 0.5
    shape = np.array([[middle, ZOOM, 0], [middle, 0, ZOOM], [1, 0, 0]]) @ way

    # only the part of the screen the stored picture covers
    rows, columns = np.arange(0, high + 16, 16), np.arange(0, wide + 16, 16)
    x, y = np.meshgrid(columns, rows)
    a, b, c = (shape @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])).reshape(3, *x.shape)
    size = PICTURES[0].shape[0]
    inside = (c > 0.05) & (a > 0) & (b > 0) & (a < c * size) & (b < c * size)
    if not inside.any():
        return frame
    found_y, found_x = np.where(inside)
    top, bottom = max(0, y[found_y.min(), 0] - 16), min(high, y[found_y.max(), 0] + 16)
    left, right = max(0, x[0, found_x.min()] - 16), min(wide, x[0, found_x.max()] + 16)
    shape = shape @ np.array([[1, 0, left], [0, 1, top], [0, 0, 1]])

    at = float(np.interp(steer, POSES, np.arange(len(POSES))))
    first = min(int(at), len(POSES) - 2)
    how = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    him = cv2.warpPerspective(PICTURES[first], shape, (int(right - left), int(bottom - top)), flags=how)
    if at - first > 0.02:
        other = cv2.warpPerspective(PICTURES[first + 1], shape, (int(right - left), int(bottom - top)), flags=how)
        him = cv2.addWeighted(him, 1 - (at - first), other, at - first, 0)
    if c.min() <= 0.05:              # directions behind the stored picture would show up mirrored
        ahead = shape[2, 0] * np.arange(right - left) + (shape[2, 1] * np.arange(bottom - top) + shape[2, 2])[:, None]
        him[ahead <= 0.05] = 0
    part = frame[top:bottom, left:right]
    see_through = cv2.merge([255 - him[:, :, 3]] * 3)
    part[:] = cv2.add(cv2.multiply(part, see_through, scale=1 / 255), him[:, :, :3])
    return frame
