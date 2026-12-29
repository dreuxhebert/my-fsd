"""The first-person cabin: dashboard, pillars, steering wheel and arms, drawn over the picture from the `eyes` camera.
Used by car.watch. Only on the monitor; the network's cameras never see it.

It is ray marched once on the graphics card (about a minute), then stored in models/jaywalk/cabin.npz. Changing
this file draws it again. Points are (m ahead, m right, m down) from the driver's eyes.
"""
import math
import zipfile
import zlib
from pathlib import Path
import cv2
import numpy as np
import pygame
import torch
from paths import MODELS

WIDE, HIGH = 1280, 720
EYES = {"name": "eyes", "forward": 0.75, "right": -0.36, "up": 1.30, "yaw": 0, "pitch": -7, "fov": 90,
        "size": [WIDE, HIGH], "lens": "pinhole"}

# colors, RGB
SKIN = (236, 188, 158)
SHIRT = (44, 62, 92)
WHEEL = (30, 31, 34)
METAL = (120, 123, 130)
DASH = (44, 45, 49)
TRIM = (168, 142, 118)
PILLAR = (92, 92, 96)
DOOR = (40, 41, 45)
BEZEL = (12, 12, 14)

CENTER = np.array([0.60, 0.0, 0.385])        # steering wheel
RADIUS, THICK = 0.178, 0.0155
LEAN = math.radians(22)                      # how far the top of the wheel tips away
RIGHT = np.array([0.0, 1.0, 0.0])
UP = np.array([math.sin(LEAN), 0.0, -math.cos(LEAN)])
BACK = np.array([-math.cos(LEAN), 0.0, -math.sin(LEAN)])     # out of the wheel, toward the driver
TURN = 150                                   # degrees the wheel turns at full lock
GRIP = 28                                    # hands sit this many degrees above 3 and 9 o'clock
SLIP = 50                                    # past about this many degrees the wheel slides through the hands
POSES = np.linspace(-1, 1, 61)

SCREEN = np.array([0.70, 0.445, 0.320])      # middle of the touchscreen
SCREEN_SIZE = (0.40, 0.242)
SCREEN_TURN = math.radians(8)                # turned a little toward the driver


def screen_axes():
    """Right, down and toward the driver."""
    c, s = math.cos(SCREEN_TURN), math.sin(SCREEN_TURN)
    right, toward = np.array([-s, c, 0.0]), np.array([-c, -s, 0.0])
    down = 0.995 * np.array([0, 0, 1.0]) + 0.10 * toward          # the top leans away
    return right, down, np.cross(right, down) * np.sign(np.cross(right, down) @ toward)


def on_rim(side, along, turn, out, spin):
    """A point around the rim at one hand. along: m toward 12 o'clock, turn: degrees around the tube
    (0 faces the driver, 90 outside, 180 far side), out: m from the middle of the tube."""
    angle = math.radians(GRIP + side * spin) + along / RADIUS
    outward = side * math.cos(angle) * RIGHT + math.sin(angle) * UP
    t = math.radians(turn)
    return CENTER + (RADIUS + out * math.sin(t)) * outward + out * math.cos(t) * BACK


def arms(spin):
    """Both arms as rounded sticks: {part: [(from, to, radius, radius)]}."""
    parts = {"fingers": [], "hand": [], "shirt": []}
    for side in (-1, 1):
        palm = on_rim(side, -0.004, 30, 0.046, spin)
        moved = palm - on_rim(side, -0.004, 30, 0.046, 0)
        elbow = np.array([0.20, side * 0.27, 0.60]) + moved * 0.45
        shoulder = np.array([-0.12, side * 0.24, 0.40])
        toward = (elbow - palm) / np.linalg.norm(elbow - palm)
        wrist = palm + toward * 0.085 + [0, 0, 0.004]
        for n, along in enumerate((0.035, 0.0115, -0.0115, -0.034)):
            size = (0.0112, 0.0117, 0.0112, 0.0100)[n]
            chain = [on_rim(side, along, turn, out, spin) for turn, out in
                     ((44, 0.041), (86, 0.031), (130, 0.0285), (180, 0.0275), (222, 0.0275))]
            for a, b in zip(chain, chain[1:]):
                parts["fingers"].append((a, b, size, size))
            parts["hand"].append((chain[0], wrist, 0.0130, 0.0205))     # back of the hand
        thumb = [wrist + toward * -0.025, on_rim(side, 0.012, -14, 0.040, spin), on_rim(side, 0.040, -26, 0.030, spin),
                 on_rim(side, 0.060, -28, 0.028, spin)]
        for a, b, r, q in zip(thumb, thumb[1:], (0.0180, 0.0148, 0.0122), (0.0148, 0.0122, 0.0110)):
            parts["fingers" if r < 0.018 else "hand"].append((a, b, r, q))
        parts["hand"].append((wrist, elbow, 0.0228, 0.036))
        cuff = wrist + toward * 0.055
        parts["shirt"] += [(cuff, cuff + toward * 0.012, 0.0345, 0.0345), (cuff, elbow, 0.0315, 0.048),
                           (elbow, shoulder, 0.048, 0.060)]
    return parts


class Shape:
    """Distance from points to each part. Every part is a function p -> distance, with one color."""

    def __init__(self, device):
        self.device, self.parts, self.paint, self.shine = device, [], [], []

    def tensor(self, v):
        return torch.tensor(np.array(v), dtype=torch.float32, device=self.device)

    def add(self, how, paint, shine=0.0):
        self.parts.append(how)
        self.paint.append(paint)
        self.shine.append(shine)

    def sticks(self, sticks, blend):
        a, b, ra, rb = (self.tensor(c) for c in zip(*sticks))
        ab = b - a

        def how(p):
            ap = p[:, None] - a
            h = ((ap * ab).sum(2) / (ab * ab).sum(1)).clamp(0, 1)
            d = (ap - h[..., None] * ab).norm(dim=2) - (ra + (rb - ra) * h)
            return -blend * torch.logsumexp(-d / blend, 1)      # smooth union
        return how

    def box(self, middle, half, soft, axes=np.eye(3)):
        middle, half, axes = self.tensor(middle), self.tensor(half) - soft, self.tensor(axes)

        def how(p):
            q = ((p - middle) @ axes.T).abs() - half
            return q.clamp(min=0).norm(dim=1) + q.max(1).values.clamp(max=0) - soft
        return how

    def ring(self):
        middle, right, up, back = (self.tensor(v) for v in (CENTER, RIGHT, UP, BACK))

        def how(p):
            q = p - middle
            return torch.hypot(torch.hypot(q @ right, q @ up) - RADIUS, q @ back) - THICK
        return how

    def __call__(self, p):
        return torch.stack([part(p) for part in self.parts], 1)


def cabin(device):
    """Everything that never moves."""
    s = Shape(device)
    s.add(s.box([1.12, 0.35, 0.505], [0.36, 1.6, 0.115], 0.045), DASH)                        # top of the dash
    s.add(s.box([0.775, 0.35, 0.480], [0.03, 1.6, 0.019], 0.008), TRIM, 0.15)                # wood strip
    s.add(s.box([1.10, 0.35, 0.83], [0.32, 1.6, 0.30], 0.03), DOOR)                          # below it
    s.add(s.sticks([([1.02, -0.60, 0.40], [0.30, -0.50, -0.42], 0.040, 0.046)], 0.001), PILLAR)
    s.add(s.sticks([([1.02, 1.32, 0.40], [0.30, 1.22, -0.42], 0.040, 0.046)], 0.001), PILLAR)
    s.add(s.box([0.30, -0.72, 0.745], [0.75, 0.13, 0.38], 0.05), DOOR)                        # driver's door
    right, down, out = screen_axes()
    half = [SCREEN_SIZE[0] / 2 + 0.008, SCREEN_SIZE[1] / 2 + 0.008, 0.008]
    s.add(s.box(SCREEN - out * 0.009, half, 0.007, np.stack([right, down, out])), BEZEL, 0.5)
    s.add(s.sticks([(SCREEN - out * 0.02, SCREEN + [0.12, 0, 0.10], 0.02, 0.03)], 0.001), BEZEL)
    return s


def driver(steer, device):
    """The wheel and the arms at one steering amount."""
    spin = -TURN * steer                                  # degrees counterclockwise
    hands = SLIP * math.tanh(spin / SLIP)
    s = Shape(device)
    parts = arms(hands)
    fingers, hand = s.sticks(parts["fingers"], 0.0012), s.sticks(parts["hand"], 0.006)
    s.add(lambda p: -0.004 * torch.logaddexp(-fingers(p) / 0.004, -hand(p) / 0.004), SKIN)
    s.add(s.sticks(parts["shirt"], 0.004), SHIRT)
    s.add(s.ring(), WHEEL, 0.25)
    t = math.radians(spin)
    x, y = math.cos(t) * RIGHT + math.sin(t) * UP, -math.sin(t) * RIGHT + math.cos(t) * UP
    hub = CENTER - 0.022 * BACK
    axes = np.stack([x, y, BACK])
    s.add(s.box(hub, [0.062, 0.050, 0.020], 0.018, axes), WHEEL, 0.15)
    for way, wide in ((x, 0.013), (-x, 0.013), (-y, 0.011)):
        s.add(s.sticks([(hub + way * 0.045, CENTER + way * (RADIUS - 0.004), wide * 1.25, wide * 0.8)], 0.001), WHEEL, 0.15)
    for way in (x, -x):                                   # scroll wheels
        s.add(s.sticks([(hub + way * 0.088 + BACK * 0.018 - y * 0.007, hub + way * 0.088 + BACK * 0.018 + y * 0.007, 0.0065, 0.0065)],
                       0.001), METAL, 0.6)
    return s


def rays(wide, high, device, chosen=None):
    """Directions through the pixels of the eyes camera."""
    n = torch.arange(wide * high, device=device) if chosen is None else chosen
    u = ((n % wide) + 0.5) / wide * 2 - 1
    v = (torch.div(n, wide, rounding_mode="floor") + 0.5) / wide * 2 - high / wide
    t = math.radians(EYES["pitch"])
    way = torch.stack([math.cos(t) + v * math.sin(t), u, -math.sin(t) + v * math.cos(t)], 1)
    return way / way.norm(dim=1, keepdim=True)


def trace(shape, way):
    """RGBA along each ray."""
    far = torch.full((len(way),), 0.10, device=way.device)
    going = torch.arange(len(way), device=way.device)
    for _ in range(90):
        d = shape(way[going] * far[going, None]).min(1).values
        far[going] = far[going] + d.clamp(min=0) * 0.9
        going = going[(d > 0.0004) & (far[going] < 2.5)]
        if not len(going):
            break
    out = torch.zeros(len(way), 4, device=way.device)
    near, part = shape(way * far[:, None]).min(1)
    hit = ((near < 0.002) & (far < 2.4)).nonzero()[:, 0]
    if not len(hit):
        return out
    p, part, way = way[hit] * far[hit, None], part[hit], way[hit]
    e = 0.0008
    corners = shape.tensor([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]])
    n = sum(c * shape(p + c * e).min(1).values[:, None] for c in corners)
    n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-6)
    open_air = 1.0                   # corners and places close to something get less light
    for step, weight in ((0.008, 0.35), (0.022, 0.30), (0.06, 0.25)):
        open_air = open_air - weight * (1 - shape(p + n * step).min(1).values / step).clamp(0, 1)
    window = shape.tensor([0.62, -0.28, -0.73])          # daylight through the windshield
    light = 0.36 + 0.20 * (0.5 - 0.5 * n[:, 2]) + 0.52 * ((n @ window) * 0.75 + 0.25).clamp(min=0)
    glint = (n * torch.nn.functional.normalize(window - way, dim=1)).sum(1).clamp(min=0) ** 40
    color = shape.tensor(shape.paint)[part] * (light * open_air.clamp(min=0.25))[:, None]
    color = color + 170 * (glint * shape.tensor(shape.shine)[part])[:, None]
    out[hit] = torch.cat([color.clamp(0, 255), torch.full((len(hit), 1), 255.0, device=way.device)], 1)
    return out


def render(shape, wide=WIDE, high=HIGH):
    """RGBA picture: a rough look to find the shape, every pixel there, then 4 rays per pixel along the edges."""
    pool = torch.nn.functional.max_pool2d

    def look(w, h, chosen=None):
        return torch.cat([trace(shape, r) for r in rays(w, h, shape.device, chosen).split(120000)])
    with torch.no_grad():
        rough = look(wide // 8, high // 8)[:, 3].reshape(1, 1, high // 8, wide // 8)
        busy = torch.nn.functional.interpolate(pool(rough, 3, 1, 1), size=(high, wide)).flatten().nonzero()[:, 0]
        picture = torch.zeros(wide * high, 4, device=shape.device)
        picture[busy] = look(wide, high, busy)
        flat = picture.T.reshape(1, 4, high, wide)
        edges = ((pool(flat, 3, 1, 1) + pool(-flat, 3, 1, 1)).amax(1) > 14).flatten().nonzero()[:, 0]
        corner = torch.div(edges, wide, rounding_mode="floor") * 4 * wide + (edges % wide) * 2
        four = torch.stack([corner, corner + 1, corner + 2 * wide, corner + 2 * wide + 1], 1).flatten()
        picture[edges] = look(wide * 2, high * 2, four).reshape(-1, 4, 4).mean(1)
        return picture.reshape(high, wide, 4).round().byte().cpu().numpy()


def build():
    """The cabin and every steering pose, drawn now or loaded from last time."""
    saved = MODELS / "cabin.npz"
    version = zlib.crc32(Path(__file__).read_bytes())
    try:
        with np.load(saved) as f:
            if int(f["version"]) == version:
                return f["cabin"], int(f["top"]), f["poses"]
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        pass
    print("drawing the cabin, about a minute (only the first time)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    still = render(cabin(device))
    poses = np.stack([render(driver(s, device)) for s in POSES])
    top = int(poses[..., 3].any((0, 2)).argmax())         # the wheel only covers the lower part
    poses = poses[:, top:]
    np.savez_compressed(saved, version=version, cabin=still, top=top, poses=poses)
    if device == "cuda":
        torch.cuda.empty_cache()
    return still, top, poses


def screen_corners():
    """Where the touchscreen's corners land in the picture."""
    right, down, _ = screen_axes()
    t, out = math.radians(EYES["pitch"]), []
    for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        a, r, d = SCREEN + right * x * SCREEN_SIZE[0] / 2 + down * y * SCREEN_SIZE[1] / 2
        ahead, below = a * math.cos(t) - d * math.sin(t), a * math.sin(t) + d * math.cos(t)
        out.append([WIDE / 2 * (1 + r / ahead), HIGH / 2 + WIDE / 2 * below / ahead])
    return np.float32(out)


def looking_at_screen():
    """Where the touchscreen's corners land after leaning over to it: straight on, and big."""
    high = HIGH * 0.86
    wide = high * SCREEN_SIZE[0] / SCREEN_SIZE[1]
    x, y = (WIDE - wide) / 2, (HIGH - high) / 2
    return np.float32([[x, y], [x + wide, y], [x + wide, y + high], [x, y + high]])


def lay_over(frame, layer, light):
    """Blend an RGBA layer (color already multiplied by opacity) onto an RGB picture, in place."""
    see_through = cv2.merge([255 - layer[:, :, 3]] * 3)
    color = cv2.convertScaleAbs(layer[:, :, :3], alpha=light)
    frame[:] = cv2.add(cv2.multiply(frame, see_through, scale=1 / 255), color)


class Cabin:
    def __init__(self):
        self.still, self.top, self.poses = build()
        self.light = None
        self.spots, self.leaned = screen_corners(), looking_at_screen()
        self.to_screen = None                    # from the window to the touchscreen, for the mouse

    def draw(self, frame, panel, steer, lean=0.0):
        """frame: RGB picture from the eyes camera, drawn on in place. panel: pygame surface for the touchscreen.
        steer: -1 (left) to 1 (right). lean: 0 looks at the road, 1 looks at the touchscreen."""
        bright = min(1.0, max(0.22, cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).mean() / 105))
        self.light = bright if self.light is None else self.light + (bright - self.light) * 0.05     # darker at night
        lay_over(frame, self.still, self.light)

        picture = np.ascontiguousarray(pygame.surfarray.array3d(panel).swapaxes(0, 1))
        high, wide = picture.shape[:2]
        spots = self.spots + (self.leaned - self.spots) * np.float32(lean)
        if lean > 0:
            # turning your head moves the whole cabin the way the touchscreen moves
            move = cv2.getPerspectiveTransform(self.spots, spots)
            frame[:] = cv2.warpPerspective(frame, move, (WIDE, HIGH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self.to_screen = cv2.getPerspectiveTransform(spots, np.float32([[0, 0], [wide, 0], [wide, high], [0, high]]))

        # shrink it properly first when it is drawn small, or thin lines flicker
        small = min(1.0, 1.15 * float(np.linalg.norm(spots[1] - spots[0])) / wide)
        if small < 0.95:
            picture = cv2.resize(picture, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
            high, wide = picture.shape[:2]
        x0, y0 = np.maximum(np.floor(spots.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(spots.max(0)).astype(int), [WIDE, HIGH])
        shape = cv2.getPerspectiveTransform(np.float32([[0, 0], [wide, 0], [wide, high], [0, high]]), np.float32(spots - [x0, y0]))
        size = (int(x1 - x0), int(y1 - y0))
        moved = cv2.warpPerspective(picture, shape, size, flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full((high, wide), 255, np.uint8), shape, size)
        lay_over(frame[y0:y1, x0:x1], np.dstack([moved, mask]), 1.0)

        pose = self.poses[int(np.abs(POSES - steer).argmin())]
        if lean > 0:
            whole = np.zeros((HIGH, WIDE, 4), np.uint8)
            whole[self.top:] = pose
            move = np.array([[1, 0, -300 * lean], [0, 1, 150 * lean], [0, 0, 1]]) @ move     # and keeps the arm off the settings
            lay_over(frame, cv2.warpPerspective(whole, move, (WIDE, HIGH), flags=cv2.INTER_LINEAR), self.light)
        else:
            lay_over(frame[self.top:], pose, self.light)
        return frame

    def on_screen(self, spot):
        """A place in the window (the mouse) as a place on the touchscreen."""
        if self.to_screen is None:
            return -1, -1
        x, y, w = self.to_screen @ [spot[0], spot[1], 1.0]
        return x / w, y / w
