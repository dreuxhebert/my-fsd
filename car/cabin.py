"""The first-person cabin: our Model Y's pillars, doors, mirrors and seats, with our own dash, wheel, screen and arms.
Drawn over the picture from the `eyes` camera. Used by car.watch. Only on the monitor; the network's cameras never see it.

It is lit once by hundreds of small lights from all over the sky, each with its own shadows, so daylight comes in
through the windows. That can take a few minutes, then it is stored in models/jaywalk/cabin.npz. Changing this file
draws it again. The light strip is kept apart, so it can have any color.

cabin_parts.npz comes from the same model as the car on the screen, see CREDITS.md.
Points for the wheel and arms are (m ahead, m right, m down) from the driver's eyes; the graphics card
gets (right, up, back).
"""
import math
import zipfile
import zlib
from pathlib import Path
import cv2
import moderngl
import numpy as np
import pygame
import torch
from car.screen import Screen, view_matrix
from paths import MODELS

WIDE, HIGH = 1280, 720
EYES = {"name": "eyes", "forward": 0.75, "right": -0.36, "up": 1.30, "yaw": 0, "pitch": -2, "fov": 90,
        "size": [WIDE, HIGH], "lens": "pinhole"}
SEAT = np.array([-0.40, 1.24, 0.18])         # the driver's eyes in the car: right of the middle, up, back
PARTS = Path(__file__).with_name("cabin_parts.npz")

CENTER = np.array([0.60, 0.0, 0.445])        # steering wheel
RADIUS, THICK = 0.178, 0.0155
LEAN = math.radians(22)                      # how far the top of the wheel tips away
RIGHT = np.array([0.0, 1.0, 0.0])
UP = np.array([math.sin(LEAN), 0.0, -math.cos(LEAN)])
BACK = np.array([-math.cos(LEAN), 0.0, -math.sin(LEAN)])     # out of the wheel, toward the driver
TURN = 150                                   # degrees the wheel turns at full lock
GRIP = 28                                    # hands sit this many degrees above 3 and 9 o'clock
SLIP = 50                                    # past about this many degrees the wheel slides through the hands
POSES = np.linspace(-1, 1, 61)

SCREEN = np.array([0.78, 0.480, 0.330])      # middle of the touchscreen
SCREEN_SIZE = (0.40, 0.242)
SCREEN_TURN = math.radians(8)                # turned a little toward the driver

# what things are made of: color (linear), how rough, how much it reflects
STUFF = {
    "paint": ((0.50, 0.51, 0.54), 0.25, 0.9), "trim": ((0.030, 0.031, 0.034), 0.60, 0.5), "cloth": ((0.34, 0.335, 0.33), 0.95, 0.1),
    "mirror": ((0.10, 0.12, 0.15), 0.12, 2.5), "black": ((0.012, 0.012, 0.014), 0.25, 1.0), "seat": ((0.62, 0.61, 0.59), 0.60, 0.4),
    "pad": ((0.040, 0.041, 0.045), 0.62, 0.5), "gap": ((0.004, 0.004, 0.005), 0.90, 0.0), "panel": ((0.016, 0.016, 0.018), 0.38, 1.0),
    "leather": ((0.020, 0.020, 0.022), 0.42, 0.9), "metal": ((0.45, 0.46, 0.48), 0.28, 2.2), "strip": ((0.55, 0.55, 0.58), 0.40, 0.5),
    "skin": ((0.50, 0.275, 0.185), 0.48, 0.55), "nail": ((0.62, 0.40, 0.32), 0.25, 0.9), "cuff": ((0.090, 0.095, 0.110), 0.95, 0.1),
    "sleeve": ((0.105, 0.110, 0.126), 0.95, 0.1),
}
KIND = {name: n for n, name in enumerate(STUFF)}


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
    """Both arms as rounded sticks: {part: [(from, to, radius, radius)]}, and where the thumbnails are."""
    parts = {"fingers": [], "hand": [], "cuff": [], "sleeve": [], "nail": []}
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
        cuff = wrist + toward * 0.026
        parts["cuff"].append((cuff, cuff + toward * 0.036, 0.0300, 0.0325))
        parts["sleeve"] += [(cuff + toward * 0.042, elbow, 0.0375, 0.054), (elbow, shoulder, 0.054, 0.066)]
        parts["nail"].append(thumb[3] - toward * 0.004 + BACK * 0.0085)
    return parts


def glv(p):
    """(ahead, right, down) to the graphics card's (right, up, back)."""
    p = np.asarray(p, float)
    return np.stack([p[..., 1], -p[..., 2], -p[..., 0]], -1)


# ---------- solid shapes, as triangles: place, direction it faces, what it is made of ----------
class Mesh:
    def __init__(self):
        self.rows = []

    def add(self, p, n, index, kind):
        kind = np.broadcast_to(np.asarray(kind, float).reshape(-1, 1) if np.ndim(kind) else float(kind), (len(p), 1))
        self.rows.append(np.hstack([p, n, kind])[np.asarray(index).ravel()])

    def sheet(self, p, kind, loop=False, flip=False):
        """A bent sheet through rows x columns of points. loop: the columns go all the way round."""
        du = np.gradient(p, axis=0)
        dv = (np.roll(p, -1, 1) - np.roll(p, 1, 1)) if loop else np.gradient(p, axis=1)
        n = np.cross(du, dv) * (-1 if flip else 1)
        n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12
        rows, columns = p.shape[:2]
        i, j = np.meshgrid(np.arange(rows - 1), np.arange(columns if loop else columns - 1), indexing="ij")
        a, b = i * columns + j, i * columns + (j + 1) % columns
        index = np.stack([a, b, a + columns, a + columns, b, b + columns], -1)
        self.add(p.reshape(-1, 3), n.reshape(-1, 3), index, kind if np.ndim(kind) == 0 else np.repeat(kind, columns))

    def stick(self, a, b, ra, rb, kind, around=14):
        """A rounded stick between two points."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        way = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        side = np.cross(way, [0, 1, 0] if abs(way[1]) < 0.9 else [1, 0, 0])
        side /= np.linalg.norm(side)
        other = np.cross(way, side)
        t = np.linspace(0, 2 * math.pi, around, endpoint=False)
        ring = np.cos(t)[:, None] * side + np.sin(t)[:, None] * other
        rows = [a + way * math.sin(v) * ra + ring * math.cos(v) * ra for v in np.linspace(-math.pi / 2, 0, 5)]
        rows += [b + way * math.sin(v) * rb + ring * math.cos(v) * rb for v in np.linspace(0, math.pi / 2, 5)]
        self.sheet(np.array(rows), kind, loop=True, flip=True)

    def corners(self):
        return np.vstack(self.rows).astype("f4")


def smooth_line(points, many):
    """A soft curve through a few points, evenly spaced."""
    p = np.asarray(points, float)
    for _ in range(3):                                   # cut the corners, keep the ends
        q = np.empty((2 * len(p) - 2, p.shape[1]))
        q[0::2], q[1::2] = p[:-1] * 0.75 + p[1:] * 0.25, p[:-1] * 0.25 + p[1:] * 0.75
        p = np.vstack([p[:1], q, p[-1:]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], many)
    return np.column_stack([np.interp(t, s, p[:, k]) for k in range(p.shape[1])])


DASH = -0.17                                             # moves the whole dash up or down


def across(line, mesh, kind, x0=-0.80, x1=0.80, many=80):
    """Pull a side view (back, up) through the width of the car. The dash wraps around a little at the ends."""
    x = np.linspace(x0, x1, many)
    p = np.zeros((len(line), many, 3))
    p[..., 0] = x
    # near the windshield the ends sweep up to the pillars
    ends, far = np.clip((np.abs(x) - 0.575) / 0.10, 0, 1), np.clip((-0.78 - line[:, 0]) / 0.20, 0, 1)
    p[..., 1] = line[:, None, 1] + DASH + 0.240 * (far * far * (3 - 2 * far))[:, None] * ends * ends * (3 - 2 * ends)
    p[..., 2] = line[:, None, 0] + 0.055 * np.abs(x / 0.75) ** 2.6
    mesh.sheet(p - SEAT, kind, flip=True)


STRIP = (-0.745, 1.0125)                                # where the light strip runs: back, up


def cut(p, n, kind, out):
    """Slice triangles where `out` (a number at each corner) goes above 0 and keep the rest."""
    keep = []
    for i in range(0, len(p), 3):
        o = out[i:i + 3]
        if (o <= 0).all():
            keep += [(p[j], n[j], kind[j]) for j in (i, i + 1, i + 2)]
        elif (o <= 0).any():
            shape = []
            for j in range(3):
                a, b = i + j, i + (j + 1) % 3
                if out[a] <= 0:
                    shape.append((p[a], n[a], kind[a]))
                if (out[a] <= 0) != (out[b] <= 0):
                    t = out[a] / (out[a] - out[b])
                    shape.append((p[a] + t * (p[b] - p[a]), n[a] + t * (n[b] - n[a]), kind[a]))
            for j in range(1, len(shape) - 1):
                keep += [shape[0], shape[j], shape[j + 1]]
    return tuple(np.array(v) for v in zip(*keep))


def door_strip(side, many=24):
    """The light strip along a door, from the end of the dash back along the armrest side. -1 left, 1 right."""
    with np.load(PARTS) as f:
        index = np.cumsum(f["steps"])
        p = (f["at"] / 8000)[index].reshape(-1, 3, 3)
        p = p[(f["kind"][index].reshape(-1, 3)[:, 0] == KIND["trim"]) & (p[..., 0] * side > 0.55).all(1)]
    t = np.linspace(0, 1, many)
    line = np.column_stack([0 * t, STRIP[1] + DASH + 0.225 * t, -0.695 + 0.56 * t])
    a, ab, ac = p[:, 0], p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    size = ab[:, 1] * ac[:, 2] - ab[:, 2] * ac[:, 1]
    ok = np.abs(size) > 1e-9
    a, ab, ac, size = a[ok], ab[ok], ac[ok], size[ok]
    for q in line:                                       # the door's surface at this height and place
        d = q - a
        u = (d[:, 1] * ac[:, 2] - d[:, 2] * ac[:, 1]) / size
        v = (ab[:, 1] * d[:, 2] - ab[:, 2] * d[:, 1]) / size
        hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        q[0] = side * (np.abs(a[hit, 0] + u[hit] * ab[hit, 0] + v[hit] * ac[hit, 0]).min() if hit.any() else np.nan)
    good = ~np.isnan(line[:, 0])
    line[:, 0] = np.interp(t, t[good], line[good, 0]) - side * 0.002
    return line - SEAT


def dash_strip(many=48):
    x = np.linspace(-0.73, 0.73, many)
    return np.column_stack([x, np.full(many, STRIP[1] + DASH), STRIP[0] + 0.055 * np.abs(x / 0.75) ** 2.6 + 0.004]) - SEAT


def cabin():
    """Everything that never moves."""
    m = Mesh()
    with np.load(PARTS) as f:
        p, n, index = f["at"] / 8000 - SEAT, f["up"] / 127, np.cumsum(f["steps"])
        p, n, kind = p[index], n[index], f["kind"].astype(float)[index]      # its numbers are the first six of STUFF
    # the feet of the pillars reach into the windshield, so cut them off
    at = p + SEAT
    foot = np.repeat(((np.abs(at[:, 0]) < 0.80) & (at[:, 1] > 1.0)).reshape(-1, 3).all(1), 3)
    p, n, kind = cut(p, n, kind, np.where(foot, -0.90 - at[:, 2], -1.0))
    ahead = np.repeat((p[:, 2] + SEAT[2] > -1.25).reshape(-1, 3).all(1), 3)     # nothing from in front of the windshield
    p, n, kind = p[ahead], n[ahead], kind[ahead]
    m.add(p, n, np.arange(len(p)), kind)
    for side in (-1, 1):
        line = door_strip(side)
        for a, b in zip(line, line[1:]):
            m.stick(a, b, 0.0030, 0.0030, KIND["strip"], 8)
    across(smooth_line([(-1.30, 0.960), (-1.05, 1.000), (-0.82, 1.012), (-0.69, 1.010), (-0.625, 1.004), (-0.614, 0.978), (-0.628, 0.954), (-0.66, 0.950), (-0.70, 0.948)], 70), m, KIND["pad"])
    across(np.array([(-0.70, 0.949), (-0.70, 0.93), (-0.70, 0.905)]), m, KIND["gap"])
    across(smooth_line([(-0.70, 0.934), (-0.655, 0.935), (-0.642, 0.932), (-0.630, 0.905), (-0.618, 0.879), (-0.625, 0.872), (-0.66, 0.868)], 40), m, KIND["panel"])
    across(smooth_line([(-0.68, 0.872), (-0.618, 0.866), (-0.600, 0.845), (-0.602, 0.79), (-0.625, 0.72), (-0.68, 0.64), (-0.78, 0.56)], 50), m, KIND["pad"])
    t = np.linspace(0, 2 * math.pi, 9)
    across(np.column_stack([STRIP[0] + 0.0030 * np.cos(t), STRIP[1] + 0.0030 * np.sin(t)]), m, KIND["strip"], -0.74, 0.74, 120)

    # the touchscreen: a thin rounded slab on a stalk
    right, down, out = screen_axes()
    half, soft = np.array([SCREEN_SIZE[0] / 2 + 0.009, SCREEN_SIZE[1] / 2 + 0.009]), 0.014
    corner = np.linspace(0, math.pi / 2, 9)
    round_corner = lambda sx, sy, a: np.column_stack([sx * (half[0] - soft) + soft * np.cos(a), sy * (half[1] - soft) + soft * np.sin(a)])
    outline = np.vstack([round_corner(1, 1, corner), round_corner(-1, 1, corner + math.pi / 2), round_corner(-1, -1, corner + math.pi), round_corner(1, -1, corner + 1.5 * math.pi)])
    rows = []
    for inset, depth in ((half.min(), 0.0), (0.004, 0.0), (0.0012, -0.0012), (0.0, -0.004), (0.0, -0.011), (0.004, -0.016), (half.min(), -0.016)):
        q = outline * np.maximum(0.0, 1 - inset / half)
        rows.append(SCREEN + q[:, :1] * right + q[:, 1:] * down + depth * out)
    m.sheet(glv(np.array(rows)), KIND["black"], loop=True)
    m.stick(glv(SCREEN - out * 0.02), glv(SCREEN + np.array([0.14, 0, 0.09])), 0.018, 0.026, KIND["black"])

    # the glass of the rearview mirror, tipped so the driver sees the back window in it
    middle = np.array([-0.012, 1.398, -0.372]) - SEAT
    t = np.linspace(0, 2 * math.pi, 96, endpoint=False)
    edge = np.column_stack([0.119 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.42, 0.0255 * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.62, 0 * t])
    glass = middle + np.linspace(0, 1, 12)[:, None, None] * edge
    n = np.arange(96)
    index = [np.stack([k * 96 + n, k * 96 + (n + 1) % 96, (k + 1) * 96 + n, (k + 1) * 96 + n, k * 96 + (n + 1) % 96, (k + 1) * 96 + (n + 1) % 96], 1) for k in range(11)]
    facing = -middle / np.linalg.norm(middle) + np.array([0, 0.02, 1.0])
    m.add(glass.reshape(-1, 3), np.tile(facing / np.linalg.norm(facing), (12 * 96, 1)), np.concatenate(index), KIND["mirror"])
    # dark floor and footwell, so the road never shows through
    across(np.array([(-0.78, 0.60), (-0.77, 0.40), (-0.70, 0.27), (0.5, 0.25)]), m, KIND["gap"], -0.85, 0.85)
    return m.corners()


def wheel(spin):
    """The steering wheel, turned `spin` degrees counterclockwise."""
    m, t = Mesh(), math.radians(spin)
    x, y = math.cos(t) * RIGHT + math.sin(t) * UP, -math.sin(t) * RIGHT + math.cos(t) * UP
    place = lambda a, b, c: glv(CENTER + a[..., None] * x + b[..., None] * y + c[..., None] * BACK)
    a, b = np.linspace(0, 2 * math.pi, 160, endpoint=False), np.linspace(0, 2 * math.pi, 28, endpoint=False)
    a, b = np.meshgrid(a, b)
    size = RADIUS * (1 - 0.055 * np.clip(-np.sin(a) - 0.55, 0, 1) / 0.45)          # a little flat at the bottom
    m.sheet(place((size + THICK * np.cos(b)) * np.cos(a), (size + THICK * np.cos(b)) * np.sin(a), THICK * 0.92 * np.sin(b)), KIND["leather"], loop=True)

    # the middle and its spokes are one smooth piece: how far it reaches in every direction
    a = np.linspace(0, 2 * math.pi, 1200, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    reach = (np.abs(c / 0.076) ** 3.2 + np.abs((s + 0.06) / 0.057) ** 3.2) ** (-1 / 3.2)
    for way, wide in ((0.0, 0.0165), (math.pi, 0.0165), (-math.pi / 2, 0.0140)):
        off = np.abs((a - way + math.pi) % (2 * math.pi) - math.pi)
        arm = np.where(off < 1.2, np.minimum(0.172, wide / np.maximum(np.sin(np.minimum(off, 1.5)), 1e-3)), 0)
        reach = 0.006 * np.logaddexp(reach / 0.006, arm / 0.006)
    reach = np.minimum(np.convolve(np.r_[reach[-6:], reach, reach[:6]], np.ones(13) / 13, "valid"), 0.174)
    outline = np.column_stack([reach * c, reach * s])    # the same outline in even steps, so its corners stay clean
    outline = np.vstack([outline, outline[:1]])
    far = np.r_[0, np.cumsum(np.hypot(*np.diff(outline, axis=0).T))]
    even = np.linspace(0, far[-1], 900, endpoint=False)
    outline = np.column_stack([np.interp(even, far, outline[:, 0]), np.interp(even, far, outline[:, 1])])
    reach = np.hypot(*outline.T)
    c, s = outline.T / reach
    k = np.r_[np.linspace(0, 0.8, 14), np.linspace(0.83, 1, 16)][:, None]
    r = k * reach
    # rounded near its edge, flat further in
    edge = np.min(np.hypot((r * c)[..., None] - reach * c, (r * s)[..., None] - reach * s), axis=2)
    edge = np.clip(edge / 0.016, 0, 1)
    high = 0.021 * np.sqrt(np.clip(1 - (1 - edge) ** 2.2, 0, 1)) * (0.45 + 0.55 * np.exp(-(r / 0.095) ** 4)) - 0.026 + 0.016 * np.clip((r - 0.07) / 0.10, 0, 1)
    m.sheet(place(r * c, r * s, np.broadcast_to(high, r.shape)), KIND["leather"], loop=True)
    m.sheet(place(r * c, r * s, np.broadcast_to(-0.030 + 0 * high, r.shape)), KIND["leather"], loop=True, flip=True)
    for side in (-1, 1):                                 # scroll wheels
        middle = CENTER + side * 0.108 * x - 0.003 * BACK
        m.stick(glv(middle - y * 0.0075), glv(middle + y * 0.0075), 0.0072, 0.0072, KIND["metal"])
    return m.corners()


# ---------- the arms: soft shapes, found by walking along every ray ----------
class Arms:
    """Distance from points to each part of the arms."""
    KINDS = ["skin", "cuff", "sleeve"]

    def __init__(self, hands, device):
        self.parts, self.device = arms(hands), device
        self.sticks = {name: [torch.tensor(np.array(c), dtype=torch.float32, device=device) for c in zip(*self.parts[name])]
                       for name in ("fingers", "hand", "cuff", "sleeve")}

    def near(self, p, name, blend):
        a, b, ra, rb = self.sticks[name]
        ab = b - a
        ap = p[:, None] - a
        h = ((ap * ab).sum(2) / (ab * ab).sum(1)).clamp(0, 1)
        d = (ap - h[..., None] * ab).norm(dim=2) - (ra + (rb - ra) * h)
        return -blend * torch.logsumexp(-d / blend, 1), h, d

    def __call__(self, p):
        fingers, hand = self.near(p, "fingers", 0.0014)[0], self.near(p, "hand", 0.007)[0]
        skin = -0.0045 * torch.logaddexp(-fingers / 0.0045, -hand / 0.0045)
        cuff, h, d = self.near(p, "cuff", 0.002)
        cuff = cuff + 0.0006 * torch.sin(p @ torch.tensor([310.0, 900.0, -420.0], device=self.device))
        sleeve = self.near(p, "sleeve", 0.010)[0]
        # folds in the cloth
        x, y, z = p.T
        fold = torch.sin(62 * x + 21 * y - 40 * z + 1.6 * torch.sin(27 * y + 19 * z)) * 0.5 + torch.sin(35 * x - 74 * y + 58 * z + 2.0 * torch.sin(23 * x)) * 0.35
        return torch.stack([skin, cuff, sleeve + 0.0034 * fold], 1)

    def see(self, way):
        """Along each ray: how far, which part (-1 is nothing), which way it faces."""
        far = torch.full((len(way),), 0.12, device=way.device)
        going = torch.arange(len(way), device=way.device)
        for _ in range(110):
            d = self(way[going] * far[going, None]).min(1).values
            far[going] = far[going] + d * 0.72
            going = going[(d > 0.0003) & (far[going] < 1.1)]
            if not len(going):
                break
        near, part = self(way * far[:, None]).min(1)
        part[(near > 0.0015) | (far > 1.0)] = -1
        hit = (part >= 0).nonzero()[:, 0]
        n = torch.zeros(len(way), 3, device=way.device)
        if len(hit):
            p, e = way[hit] * far[hit, None], 0.0007
            corners = torch.tensor([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1.0]], device=way.device)
            g = sum(c * self(p + c * e).min(1).values[:, None] for c in corners)
            n[hit] = g / g.norm(dim=1, keepdim=True).clamp(min=1e-6)
        return far, part, n

    def blockers(self):
        """The same arms as simple sticks, to throw shadows."""
        m = Mesh()
        for name in ("fingers", "hand", "cuff", "sleeve"):
            for a, b, ra, rb in self.parts[name]:
                m.stick(glv(a), glv(b), ra * 0.93, rb * 0.93, 0, 10)
        return m.corners()


def rays(chosen, wide, high, device):
    """Directions through the pixels of the eyes camera, (ahead, right, down)."""
    u = ((chosen % wide) + 0.5) / wide * 2 - 1
    v = (torch.div(chosen, wide, rounding_mode="floor") + 0.5) / wide * 2 - high / wide
    t = math.radians(EYES["pitch"])
    way = torch.stack([math.cos(t) + v * math.sin(t), u, -math.sin(t) + v * math.cos(t)], 1)
    return way / way.norm(dim=1, keepdim=True)


def look_at_arms(hands, wide, high, device):
    """Pictures of the arms: places (right, up, back) with the kind, and directions with how far."""
    shape = Arms(hands, device)
    place, facing = np.zeros((high * wide, 4), "f4"), np.zeros((high * wide, 4), "f4")
    place[:, 3], facing[:, 3] = -1, 1e9
    with torch.no_grad():
        k = 16                                           # a rough look first, to know where to look closely
        n = torch.arange((wide // k) * (high // k), device=device)
        rough = torch.zeros(len(n))
        way = rays(n, wide // k, high // k, device)
        far = torch.full((len(way),), 0.12, device=device)
        closest = torch.full((len(way),), 1e9, device=device)
        for _ in range(70):
            d = shape(way * far[:, None]).min(1).values
            closest = torch.minimum(closest, d / far)
            far = (far + d.clamp(min=0.0005) * 0.8).clamp(max=1.2)
        rough = (closest < 2.6 / (wide // k)).float().reshape(1, 1, high // k, wide // k).cpu()
        busy = torch.nn.functional.interpolate(torch.nn.functional.max_pool2d(rough, 3, 1, 1), size=(high, wide)).flatten().nonzero()[:, 0].to(device)
        nails = np.array(shape.parts["nail"])
        for chosen in busy.split(150000):
            way = rays(chosen, wide, high, device)
            far, part, n = (v.cpu().numpy() for v in shape.see(way))
            hit = part >= 0
            at, p = chosen.cpu().numpy()[hit], (way.cpu().numpy() * far[:, None])[hit]
            kind = np.array([KIND[k] for k in Arms.KINDS])[part[hit]].astype(float)
            nail = np.min([np.linalg.norm((p - q) / [1, 1, 1], axis=1) for q in nails], 0) < 0.0062
            kind[nail & (part[hit] == 0)] = KIND["nail"]
            place[at] = np.column_stack([glv(p), kind])
            facing[at] = np.column_stack([glv(n[hit]), far[hit]])
    return place.reshape(high, wide, 4), facing.reshape(high, wide, 4), shape.blockers()


# ---------- light ----------
SOLID_IN = """#version 330
uniform mat4 look; in vec3 at; in vec3 up; in float kind; out vec3 spot; out vec3 normal; out float stuff;
void main() { spot = at; normal = up; stuff = kind; gl_Position = look * vec4(at, 1); }"""
SOLID_OUT = """#version 330
in vec3 spot; in vec3 normal; in float stuff; layout(location=0) out vec4 place; layout(location=1) out vec4 facing;
void main() { vec3 n = normalize(normal), flat_ = cross(dFdx(spot), dFdy(spot)); if (dot(flat_, spot) > 0) flat_ = -flat_; if (dot(n, flat_) < 0) n = -n; place = vec4(spot, stuff); facing = vec4(n, length(spot)); }"""
DARK_OUT = "#version 330\nvoid main() {}"
WHOLE = "#version 330\nin vec2 at; void main() { gl_Position = vec4(at, 0, 1); }"
SUM_OUT = """#version 330
uniform sampler2D places; uniform sampler2D facings; uniform sampler2DShadow dark; uniform mat4 light; uniform vec3 toward; uniform vec3 power;
layout(location=0) out vec4 soft; layout(location=1) out vec4 shine;
void main() {
  ivec2 q = ivec2(gl_FragCoord.xy); vec4 p = texelFetch(places, q, 0); if (p.w < -.5) discard;
  vec3 n = texelFetch(facings, q, 0).xyz; float d = dot(n, toward); if (d <= 0) discard;
  vec3 s = (light * vec4(p.xyz + n * .0035, 1)).xyz * .5 + .5; float open = 0;
  for (int i = 0; i < 4; i++) open += texture(dark, vec3(s.xy + (vec2(i & 1, i >> 1) - .5) / 2048., s.z - .0012));
  vec3 e = power * d * open * .25; vec3 h = normalize(toward - normalize(p.xyz)); float g = max(dot(n, h), 0);
  soft = vec4(e, 1); shine = vec4(e * pow(g, 22.) * 6., 1);
}"""
LAST_OUT = """#version 330
uniform sampler2D places; uniform sampler2D facings; uniform sampler2D softs; uniform sampler2D shines;
uniform vec3 colors[20]; uniform vec2 feels[20]; uniform vec3 strip[96]; uniform int kinds[5];
layout(location=0) out vec4 picture; layout(location=1) out float glow;
float hash(vec3 p) { p = fract(p * vec3(443.897, 441.423, 437.195)); p += dot(p, p.yzx + 19.19); return fract((p.x + p.y) * p.z); }
float noise(vec3 p) { vec3 i = floor(p), f = fract(p); f = f * f * (3 - 2 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z); }
void main() {
  ivec2 q = ivec2(gl_FragCoord.xy); vec4 p = texelFetch(places, q, 0); if (p.w < -.5) { picture = vec4(0); glow = 0; return; }
  int k = int(p.w + .5); vec3 n = texelFetch(facings, q, 0).xyz, v = -normalize(p.xyz), c = colors[k]; vec2 feel = feels[k];
  vec3 soft = texelFetch(softs, q, 0).rgb, shine = texelFetch(shines, q, 0).rgb;
  if (k == kinds[0] || k == kinds[1]) c *= .86 + .28 * noise(p.xyz * 900.);         // soft plastic, leather
  else if (k == kinds[2] || k == kinds[3]) c *= .80 + .40 * noise(p.xyz * 700.);           // cloth
  else if (k == kinds[4]) {                               // skin: a little uneven, light comes through where it is dark
    c *= mix(vec3(1.10, .92, .88), vec3(.97, 1.03, 1.03), noise(p.xyz * 95.)) * (.95 + .10 * noise(p.xyz * 1500.));
    soft = soft * .88 + vec3(.075, .020, .012) * (soft.g + .25);
  }
  float f = pow(1 - max(dot(n, v), 0), 5);
  // smooth things also show the bright windows and the dark roof
  vec3 r = reflect(-v, n); float window = smoothstep(-.05, .18, r.y) * smoothstep(1.05, .55, r.y) * smoothstep(.95, .2, r.z);
  vec3 image = c * soft + shine * feel.y * (.05 + .5 * f) + vec3(.80, .90, 1.05) * window * (.035 + .5 * f) * feel.y * (1 - feel.x) * .75;
  if (k == MIRROR) {                                      // the sky, buildings and road behind the car
    float up = r.y * 3., tall = .05 + .14 * noise(vec3(r.x * 14., 3, 1));
    vec3 sky = mix(vec3(.62, .70, .80), vec3(.30, .45, .68), clamp(up * 1.6, 0, 1));
    image = mix(vec3(.10, .10, .11), mix(vec3(.20, .18, .17), sky, smoothstep(tall - .05, tall + .05, up)), smoothstep(-.02, .02, up));
  }
  float s = 0;
  for (int i = 0; i < 96; i++) { vec3 l = strip[i] - p.xyz; float d2 = dot(l, l) + .0006; s += max(dot(n, l) / sqrt(d2), 0.) / d2; }
  float shown = dot(c, vec3(.3, .5, .2)); s *= (shown * .9 + .03 * feel.y) * .0016;
  if (k == STRIP) s = 1.;
  picture = vec4(pow(clamp(image * 1.55 / (1 + .32 * image), 0, 1), vec3(1 / 2.2)), 1); glow = clamp(pow(s, .75), 0, 1);
}"""


class Painter:
    """Draws solids and lights them. Everything is drawn twice as large, then shrunk for smooth edges."""

    def __init__(self, lights=260):
        self.ctx = ctx = Screen._context()
        self.size = WIDE * 2, HIGH * 2
        self.solid = ctx.program(vertex_shader=SOLID_IN, fragment_shader=SOLID_OUT)
        self.dark = ctx.program(vertex_shader="#version 330\nuniform mat4 look; in vec3 at; void main() { gl_Position = look * vec4(at, 1); }", fragment_shader=DARK_OUT)
        self.sum = ctx.program(vertex_shader=WHOLE, fragment_shader=SUM_OUT)
        self.last = ctx.program(vertex_shader=WHOLE, fragment_shader=LAST_OUT.replace("STRIP", str(KIND["strip"])).replace("MIRROR", str(KIND["mirror"])))
        texture = lambda parts=4, kind="f4": ctx.texture(self.size, parts, dtype=kind)
        self.places, self.facings, self.soft, self.shine = texture(), texture(), texture(kind="f2"), texture(kind="f2")
        for t in (self.places, self.facings):
            t.filter = moderngl.NEAREST, moderngl.NEAREST
        self.seen = ctx.framebuffer([self.places, self.facings], ctx.depth_renderbuffer(self.size))
        self.lit = ctx.framebuffer([self.soft, self.shine])
        self.picture, self.glow = ctx.texture(self.size, 4), ctx.texture(self.size, 1)
        self.done = ctx.framebuffer([self.picture, self.glow])
        self.shadow = ctx.depth_texture((2048, 2048))
        self.shadow.compare_func, self.shadow.filter = "<=", (moderngl.LINEAR, moderngl.LINEAR)
        self.shaded = ctx.framebuffer(depth_attachment=self.shadow)
        whole = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], "f4").tobytes())
        self.pass_sum, self.pass_last = (ctx.vertex_array(p, [(whole, "2f", "at")]) for p in (self.sum, self.last))
        t = math.radians(EYES["pitch"])
        look = view_matrix(np.zeros(3), np.array([0, math.sin(t), -math.cos(t)]), 2 * math.degrees(math.atan(HIGH / WIDE)), WIDE / HIGH, near=0.08, far=12)
        self.solid["look"].write(look.T.astype("f4").tobytes())
        self.lights = self.sky(lights)

        names = list(STUFF)
        self.last["colors"].write(np.array([STUFF[names[min(n, len(names) - 1)]][0] for n in range(20)], "f4").tobytes())
        self.last["feels"].write(np.array([STUFF[names[min(n, len(names) - 1)]][1:] for n in range(20)], "f4").tobytes())
        self.last["kinds"].write(np.array([KIND[k] for k in ("pad", "leather", "cuff", "sleeve", "skin")], "i4").tobytes())
        self.last["strip"].write(np.vstack([dash_strip(), door_strip(-1), door_strip(1)]).astype("f4").tobytes())

    @staticmethod
    def sky(many):
        """Lights all around, brighter where the sky is, and a soft sun in front on the left."""
        k = np.arange(many) + 0.5
        up, turn = 1 - 2 * k / many, math.pi * (1 + 5 ** 0.5) * k
        way = np.column_stack([np.sqrt(1 - up ** 2) * np.cos(turn), up, np.sqrt(1 - up ** 2) * np.sin(turn)])
        above = np.clip(up, 0, 1)[:, None]
        power = np.where(up[:, None] > 0, np.array([1.05, 1.08, 1.12]) * (1 - above) + np.array([0.80, 0.92, 1.12]) * above, np.array([0.20, 0.19, 0.18]))
        lights = [(w, p * 4 / many) for w, p in zip(way, power)]
        sun = np.array([-0.42, 0.72, -0.55])
        n = 28
        for i in range(n):
            r, t = 0.16 * math.sqrt((i + 0.5) / n), 2.39996 * i
            w = sun / np.linalg.norm(sun) + np.array([r * math.cos(t), 0, r * math.sin(t)])
            lights.append((w / np.linalg.norm(w), np.array([1.25, 1.18, 1.06]) / n))
        return lights

    def solid_from(self, corners):
        buffer = self.ctx.buffer(corners.tobytes())
        return (self.ctx.vertex_array(self.solid, [(buffer, "3f 3f 1f", "at", "up", "kind")]),
                self.ctx.vertex_array(self.dark, [(buffer, "3f 16x", "at")]), buffer)

    def draw(self, shown, blocking, extra=None):
        """shown: solids to see. blocking: solids that throw shadows. extra: places and directions seen another way."""
        ctx = self.ctx
        self.seen.use()
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST)
        self.seen.clear(0, 0, 0, -1)
        for s in shown:
            s[0].render()
        if extra is not None:
            places = np.frombuffer(self.places.read(), "f4").reshape(self.size[1], self.size[0], 4).copy()
            facings = np.frombuffer(self.facings.read(), "f4").reshape(self.size[1], self.size[0], 4).copy()
            nearer = (extra[1][::-1, :, 3] < 1e8) & ((places[..., 3] < -0.5) | (extra[1][::-1, :, 3] < facings[..., 3]))
            places[nearer], facings[nearer] = extra[0][::-1][nearer], extra[1][::-1][nearer]
            self.places.write(places.tobytes())
            self.facings.write(facings.tobytes())
        self.lit.clear()
        for unit, t in enumerate((self.places, self.facings, self.shadow, self.soft, self.shine)):
            t.use(unit)
        self.sum["places"], self.sum["facings"], self.sum["dark"] = 0, 1, 2
        for way, power in self.lights:
            middle = np.array([0.40, -0.35, -0.10])
            side = np.cross([0, 1.0, 0] if abs(way[1]) < 0.95 else [1.0, 0, 0], way)
            side /= np.linalg.norm(side)
            turn = np.stack([side, np.cross(way, side), way])
            light = np.eye(4)
            light[:3, :3] = turn / np.array([1.75, 1.75, -3.0])[:, None]
            light[:3, 3] = -light[:3, :3] @ middle
            light = light.T.astype("f4").tobytes()
            self.shaded.use()
            self.shaded.clear(depth=1.0)
            ctx.disable(moderngl.BLEND)
            ctx.enable(moderngl.DEPTH_TEST)
            self.dark["look"].write(light)
            for b in blocking:
                b[1].render()
            self.lit.use()
            ctx.disable(moderngl.DEPTH_TEST)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            self.sum["light"].write(light)
            self.sum["toward"], self.sum["power"] = tuple(way), tuple(power)
            self.pass_sum.render(moderngl.TRIANGLES)
        ctx.disable(moderngl.BLEND)
        self.done.use()
        self.last["places"], self.last["facings"], self.last["softs"], self.last["shines"] = 0, 1, 3, 4
        self.pass_last.render(moderngl.TRIANGLES)
        read = lambda t, parts: np.frombuffer(t.read(), np.uint8).reshape(self.size[1], self.size[0], parts)[::-1]
        picture = cv2.resize(read(self.picture, 4), (WIDE, HIGH), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(read(self.glow, 1).copy(), (WIDE, HIGH), interpolation=cv2.INTER_AREA)
        return picture, glow


def shining(glow):
    """Light spreads a little around the strip itself."""
    bright = np.where(glow > 170, glow, 0).astype(np.float32)
    wide = cv2.GaussianBlur(bright, (0, 0), 9) * 0.75 + cv2.GaussianBlur(bright, (0, 0), 26) * 0.60
    return np.clip(glow + wide, 0, 255).astype(np.uint8)


def paint(steers, lights=260, pose_lights=90):
    """The still cabin with its glow, and the wheel and arms at each steering amount with theirs."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    painter = Painter(lights)
    solid = painter.solid_from(cabin())
    round_wheel = painter.solid_from(wheel(0))
    still, glow = painter.draw([solid], [solid, round_wheel])
    painter.lights = painter.sky(pose_lights)
    poses, glows = [], []
    for steer in steers:
        if pygame.display.get_init():
            pygame.event.pump()                          # so Windows doesn't call the window frozen
        spin = -TURN * steer                             # degrees counterclockwise
        turned = painter.solid_from(wheel(spin))
        place, facing, sticks = look_at_arms(SLIP * math.tanh(spin / SLIP), *painter.size, device)
        blockers = np.hstack([sticks[:, :6], np.zeros((len(sticks), 1), "f4")]).astype("f4")
        arms_ = painter.solid_from(blockers)
        pose, shine = painter.draw([turned], [solid, turned, arms_], (place, facing))
        poses.append(pose)
        glows.append(shine)
        for thing in (*turned, *arms_):
            thing.release()
    painter.ctx.release()
    if device == "cuda":
        torch.cuda.empty_cache()
    return still, shining(glow), np.stack(poses), np.stack(glows)


def build():
    """The cabin and every steering pose, drawn now or loaded from last time."""
    saved = MODELS / "cabin.npz"
    version = zlib.crc32(Path(__file__).read_bytes() + PARTS.read_bytes())
    try:
        with np.load(saved) as f:
            if int(f["version"]) == version:
                return f["cabin"], f["glow"], int(f["top"]), f["poses"], f["glows"]
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        pass
    print("drawing the cabin, this can take a few minutes (only the first time)...")
    still, glow, poses, glows = paint(POSES)
    top = int(poses[..., 3].any((0, 2)).argmax())         # the wheel only covers the lower part
    poses, glows = poses[:, top:], glows[:, top:]
    np.savez_compressed(saved, version=version, cabin=still, glow=glow, top=top, poses=poses, glows=glows)
    return still, glow, top, poses, glows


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
    see_through = cv2.cvtColor(255 - layer[:, :, 3], cv2.COLOR_GRAY2RGB)
    color = cv2.convertScaleAbs(layer[:, :, :3], alpha=light)
    frame[:] = cv2.add(cv2.multiply(frame, see_through, scale=1 / 255), color)


def light_up(frame, glow, color):
    """Add the strip's light in its color. glow: how much of it reaches each pixel."""
    frame[:] = cv2.add(frame, cv2.multiply(cv2.cvtColor(glow, cv2.COLOR_GRAY2RGB), tuple(float(c) for c in color) + (0.0,), scale=1.0))


class Cabin:
    def __init__(self):
        self.still, self.glow, self.top, self.poses, self.glows = build()
        self.light = None
        self.spots, self.leaned = screen_corners(), looking_at_screen()
        self.to_screen = None                    # from the window to the touchscreen, for the mouse

    def draw(self, frame, panel, steer, lean=0.0, color=(0.66, 0.36, 1.0)):
        """frame: RGB picture from the eyes camera, drawn on in place. panel: pygame surface for the touchscreen.
        steer: -1 (left) to 1 (right). lean: 0 looks at the road, 1 looks at the touchscreen.
        color: the light strip, RGB 0 to 1."""
        bright = min(1.0, max(0.16, cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).mean() / 105))
        self.light = bright if self.light is None else self.light + (bright - self.light) * 0.05     # darker at night
        lay_over(frame, self.still, self.light)
        color = np.array(color) * (1.0 - 0.45 * self.light)      # the strip shows best in the dark
        light_up(frame, self.glow, color)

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

        n = int(np.abs(POSES - steer).argmin())
        pose, shine = self.poses[n], self.glows[n]
        if lean > 0:
            whole, lit = np.zeros((HIGH, WIDE, 4), np.uint8), np.zeros((HIGH, WIDE), np.uint8)
            whole[self.top:], lit[self.top:] = pose, shine
            move = np.array([[1, 0, -300 * lean], [0, 1, 150 * lean], [0, 0, 1]]) @ move     # and keeps the arm off the settings
            lay_over(frame, cv2.warpPerspective(whole, move, (WIDE, HIGH), flags=cv2.INTER_LINEAR), self.light)
            light_up(frame, cv2.warpPerspective(lit, move, (WIDE, HIGH), flags=cv2.INTER_LINEAR), color)
        else:
            lay_over(frame[self.top:], pose, self.light)
            light_up(frame[self.top:], shine, color)
        return frame

    def on_screen(self, spot):
        """A place in the window (the mouse) as a place on the touchscreen."""
        if self.to_screen is None:
            return -1, -1
        x, y, w = self.to_screen @ [spot[0], spot[1], 1.0]
        return x / w, y / w
