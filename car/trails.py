"""How the screen shows where the car is going: the trail in front of it, and something bigger at turns.

Trails (picked in the settings): line, lights along both sides, arches to drive through.
Turns get one of TURNS at random, never the same one twice in a row.
Distances are metres along the way ahead. x is ahead, y to the right, up is up.
"""
import math
import random
import numpy as np

TURNS = ["sky", "boards", "flyers"]


def gl(x, y, z=0.0):
    """The car's frame (ahead, right, up) to the picture's (right, up, back)."""
    return np.stack(np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float), -np.asarray(x, float)), -1)


class Way:
    """A line on the ground that can be asked for the place and direction after so many metres."""

    def __init__(self, points, step=0.5):
        p = np.asarray(points, float).reshape(-1, 2)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))] if len(p) > 1 else np.zeros(len(p))
        keep = np.r_[True, np.diff(s) > 1e-6] if len(p) else np.zeros(0, bool)
        p, s = p[keep], s[keep]
        self.length = float(s[-1]) if len(s) else 0.0
        self.t = np.arange(0, self.length + 1e-6, step)
        if len(self.t) < 3:
            self.length = 0.0
            return
        self.p = np.column_stack([np.interp(self.t, s, p[:, 0]), np.interp(self.t, s, p[:, 1])])
        for _ in range(3):                                   # round off the corners between points
            self.p[1:-1] = (self.p[:-2] + 2 * self.p[1:-1] + self.p[2:]) / 4
        d = np.gradient(self.p, axis=0)
        self.d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)

    def at(self, s):
        """Places, directions and the direction to the right."""
        place = np.column_stack([np.interp(s, self.t, self.p[:, k]) for k in (0, 1)])
        d = np.column_stack([np.interp(s, self.t, self.d[:, k]) for k in (0, 1)])
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        return place, d, np.column_stack([-d[:, 1], d[:, 0]])

    def turn(self, least=0.7):
        """The first real turn: (start, end, angle), angle in radians and positive to the right; or None."""
        if self.length < 8:
            return None
        way = np.unwrap(np.arctan2(self.d[:, 1], self.d[:, 0]))
        n = max(1, round(6 / (self.t[1] - self.t[0])))
        bend = np.abs(way[np.minimum(np.arange(len(way)) + n, len(way) - 1)] - way[np.maximum(np.arange(len(way)) - n, 0)]) > 0.30
        edges = np.flatnonzero(np.diff(np.r_[0, bend.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            angle = way[b - 1] - way[a]
            if abs(angle) > least:
                return float(self.t[a]), float(self.t[b - 1]), float(angle)
        return None


class Air:
    """Glowing shapes anywhere in the air, as see-through triangles for the screen's flat shader."""

    def __init__(self, eye, color):
        self.rows, self.eye = [], eye
        self.color = np.asarray(color, float)
        self.hot = self.color * 0.45 + 0.55

    def quads(self, a, b, c, d, color, alpha):
        """a, b: one end; c, d: the other. Each n x 3."""
        n = len(a)
        color = np.broadcast_to(np.asarray(color, float), (n, 3))
        alpha = np.broadcast_to(np.asarray(alpha, float), n)[:, None]
        edge = lambda v: np.tile([v, 0.0], (n, 1))
        l, r = (lambda p: np.hstack([p, color, alpha, edge(-0.7)])), (lambda p: np.hstack([p, color, alpha, edge(0.7)]))
        self.rows.append(np.stack([l(a), r(b), l(c), l(c), r(b), r(d)], 1).reshape(-1, 9))

    def strip(self, left, right, color, alpha=1.0):
        alpha = np.broadcast_to(np.asarray(alpha, float), len(left))[:-1]
        self.quads(left[:-1], right[:-1], left[1:], right[1:], color, alpha)

    def line(self, p, wide, color, alpha=1.0):
        """A line that always faces the camera."""
        p = np.asarray(p, float)
        n = np.cross(np.gradient(p, axis=0), self.eye - p)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        self.strip(p - n * wide / 2, p + n * wide / 2, color, alpha)

    def glow(self, p, wide, alpha=1.0):
        for k, a in ((8, 0.06), (4.5, 0.12), (2.4, 0.28)):
            self.line(p, wide * k, self.color, a * np.asarray(alpha))
        self.line(p, wide, self.hot, alpha)

    def corners(self):
        return np.vstack(self.rows).astype("f4") if self.rows else np.zeros((0, 9), "f4")


def pool(flat, spot, way, long, wide, color, alpha):
    """Soft light on the ground."""
    flat.shadow(spot[0], spot[1], math.atan2(way[1], way[0]), long, wide, alpha)
    flat.parts[-1][:, 3:6] = color


class Trails:
    """Remembers how far the car has come, so lights and arches stand still on the road."""

    def __init__(self, seed=None):
        self.random = random.Random(seed)
        self.time, self.gone, self.pulse = None, 0.0, 0.0
        self.effect, self.last, self.shown = None, None, 0.0

    def tick(self, time, speed):
        dt = 0.0 if self.time is None or time < self.time else min(0.5, time - self.time)
        if self.time is not None and time < self.time:       # a new drive
            self.effect, self.shown = None, 0.0
        self.time = time
        self.gone += speed * dt
        self.pulse += (9 + 1.6 * speed) * dt
        self.shown = min(1.0, self.shown + dt / 0.6) if self.effect else 0.0

    # ---------- the trail ----------
    def trail(self, kind, flat, air, points, speed, stop):
        ahead = np.asarray(points, float).reshape(-1, 2)
        first = np.flatnonzero(ahead[:, 0] > 2.0)
        if not len(first):
            return
        way = Way(np.vstack([[2.0, 0.0], ahead[first[0]:]]))
        reach = min(way.length, max(0.0, stop - 2.0), max(9.0, speed * 3.6) if kind == "line" else max(20.0, speed * 4.5))
        if reach < 1.5:
            return
        getattr(self, kind)(flat, air, way, reach)

    def line(self, flat, air, way, reach):
        s = np.arange(0, reach, 0.5)
        fade = np.clip((reach - s) / max(4.0, reach * 0.45), 0, 1) * np.clip(s / 1.5, 0, 1)
        p = way.at(s)[0]
        flat.ribbon(p, 2.5, air.color, 0.010, 0.20 * fade)
        flat.ribbon(p, 1.55, air.color, 0.014, 0.95 * fade)

    def lights(self, flat, air, way, reach):
        gap = 1.6
        s = np.arange(gap - self.gone % gap, reach, gap)
        place, d, right = way.at(s)
        wave = 0.35 + 0.65 * np.clip(np.cos((s - self.pulse) / 11 * math.pi), 0, 1) ** 3
        fade = np.clip((reach - s) / max(3.0, reach * 0.4), 0, 1) * np.clip(s / 1.2, 0.25, 1)
        for side in (-1, 1):
            q = place + right * side * 1.35
            for n in range(len(s)):
                pool(flat, q[n], d[n], 2.6, 1.6, air.color, 0.70 * wave[n] * fade[n])
                air.line(gl(*np.array([q[n] - d[n] * 0.38, q[n] + d[n] * 0.38]).T, 0.10), 0.17, air.hot * wave[n] + air.color * (1 - wave[n]), fade[n])

    def arches(self, flat, air, way, reach):
        gap = 5.0
        s = np.arange(gap - self.gone % gap, reach, gap)
        place, d, right = way.at(s)
        a = np.linspace(0, math.pi, 25)
        across, up = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.45 * 2.0, np.sin(a).clip(0) ** 0.45 * 2.9
        wave = 0.55 + 0.45 * np.clip(np.cos((s - self.pulse) / 12 * math.pi), 0, 1) ** 2
        # the ones over the car would only be in the way
        fade = np.clip((s - 1.0) / 4, 0, 1) * np.clip((reach - s) / max(4.0, reach * 0.5), 0.0, 1)
        for n in range(len(s)):
            air.glow(gl(*(place[n] + right[n] * across[:, None]).T, up + 0.03), 0.085, fade[n] * wave[n])
            pool(flat, place[n], d[n], 1.2, 5.2, air.color, 0.5 * fade[n] * wave[n])

    # ---------- turns ----------
    def turn(self, flat, air, route):
        """Something bigger when a turn is close. It fades as the car comes out of the turn."""
        ahead = np.asarray(route, float).reshape(-1, 2)
        way = Way(np.vstack([[0.0, 0.0], ahead[ahead[:, 0] ** 2 + ahead[:, 1] ** 2 > 0.5]]) if len(ahead) else ahead)
        found = way.turn(0.35 if self.effect else 0.7)
        if not found or found[0] > 40:
            self.effect = None
            return
        if not self.effect:
            self.effect = self.last = self.random.choice([t for t in TURNS if t != self.last])
            self.shown = 0.0
        start, end, angle = found
        shown = self.shown * min(1.0, (abs(angle) - 0.3) / 0.4)
        if shown > 0.01:
            getattr(self, self.effect)(flat, air, way, start, end, angle, shown)

    def sky(self, flat, air, way, start, end, angle, shown):
        """One big arrow that lifts off the road and bends into the turn."""
        a, b = max(5.0, start - 9), min(way.length - 6, end + 1.5)
        if b - a < 4:
            return
        b = a + (b - a) * (0.25 + 0.75 * shown)                 # it grows out of the road
        s = np.arange(a, b, 0.4)
        up = 1.0 + 4.0 * np.clip((s - a) / 14, 0, 1) ** 0.8
        c, _, right = way.at(s)
        lean = 0.35 * math.copysign(1, -angle)
        left_edge, right_edge = gl(*(c - right * 1.15).T, up + lean), gl(*(c + right * 1.15).T, up - lean)
        fade = np.clip((s - a) / 8, 0, 1) * shown
        air.strip(left_edge, right_edge, air.color, 0.62 * fade)
        for edge in (left_edge, right_edge):
            air.line(edge, 0.45, air.color, 0.16 * fade)
            air.line(edge, 0.13, air.hot, 0.95 * fade)
        tip, way_on, side = (v[0] for v in way.at([s[-1]]))
        h = up[-1]
        point, l, r, mid = gl(*(tip + way_on * 4.6), h), gl(*(tip - side * 2.7), h + 2.3 * lean), gl(*(tip + side * 2.7), h - 2.3 * lean), gl(*tip, h)
        air.quads(np.array([l, mid]), np.array([mid, r]), np.array([point, point]), np.array([point, point]), air.color, 0.8 * shown)
        for x, y in ((l, point), (r, point), (l, left_edge[-1]), (r, right_edge[-1])):
            air.line(np.linspace(x, y, 4), 0.15, air.hot, 0.95 * shown)
        for q, d in zip(*way.at(np.arange(a, b, 3.2))[:2]):
            pool(flat, q, d, 4.0, 3.0, air.color, 0.18 * shown)

    def chevron(self, air, middle, forward, up, size, bright, shown):
        """An arrow point > made of two bars. forward: where it points, up: how it stands."""
        tip, a, b = (middle + forward * f * size + up * u * size for f, u in ((0.75, 0), (-0.75, 1.25), (-0.75, -1.25)))
        thick = forward * 0.62 * size
        color = air.color * (1 - bright * 0.6) + air.hot * bright * 0.6
        for grow, tone, alpha in ((1.9, air.color, 0.14), (1.0, color, 0.60 + 0.40 * bright)):
            t = thick * grow
            for end in (a, b):
                air.quads(np.array([end - t / 2]), np.array([end + t / 2]), np.array([tip - t / 2]), np.array([tip + t / 2]), tone, alpha * shown)

    def boards(self, flat, air, way, start, end, angle, shown):
        """Arrows around the outside of the turn, lighting up one after another, like in a racing game."""
        s = np.linspace(start + (end - start) * 0.30, min(way.length - 1, end + 10), 7)
        place, d, right = way.at(s)
        outside = -math.copysign(1, angle)
        for n in range(len(s)):
            q = place[n] + right[n] * outside * 3.9
            bright = max(0.0, 1 - abs((n - self.pulse * 0.45) % 7 - 1) / 1.3)
            rise = min(1.0, max(0.0, shown * 2.2 - n * 0.17))
            self.chevron(air, gl(*q, 0.6 + 2.1 * rise), gl(*d[n]), np.array([0, 1.0, 0]), 1.5, bright, rise)
            pool(flat, q, d[n], 3.2, 2.6, air.color, (0.18 + 0.27 * bright) * rise)

    def flyers(self, flat, air, way, start, end, angle, shown):
        """Arrows that fly over the lane, through the turn, ahead of the car."""
        gap, a, b = 4.2, max(6.0, start - 12), min(way.length - 1, end + 14)
        s = np.arange(a + (self.pulse * 0.55) % gap, b, gap)
        if not len(s):
            return
        place, d, _ = way.at(s)
        fade = np.clip((s - a) / 5, 0, 1) * np.clip((b - s) / 5, 0, 1) * shown
        for n in range(len(s)):
            middle, forward = gl(*place[n], 1.7), gl(*d[n], 0.30)
            forward /= np.linalg.norm(forward)
            side = np.cross(forward, air.eye - middle)          # rolled so its flat side faces the camera
            side /= np.linalg.norm(side)
            self.chevron(air, middle, forward, side, 1.05, 0.5 + 0.5 * math.sin(s[n] * 0.5 - self.pulse * 0.5), fade[n])
            pool(flat, place[n], d[n], 3.0, 3.0, air.color, 0.30 * fade[n])
