"""The car's screen: the road, traffic, people and the planned path in 3D, drawn on the graphics card.

Screen(size).draw(...) gives an RGB picture. Used by car.watch and exam.test --watch.
Our car is car/model_y.npz (credits: car/CREDITS.md), the others come from the jaywalk folder.
Everything on it comes from the simulator, not from what the network sees. The trail is the
network's own plan when it drives, and the route when the coach drives. Turns come from the route.
Needs: pip install moderngl
"""
import gzip
import json
import math
import struct
from pathlib import Path
from types import SimpleNamespace
import cv2
import moderngl
import numpy as np
import pygame
from car.settings import PAINTS, Menu, Settings
from car.trails import Air, Trails, gl
from paths import jaywalk_root

BACK = np.array([0.075, 0.080, 0.092])         # far away everything fades into this
GROUND = np.array([0.150, 0.158, 0.176])
WHITE = (0.86, 0.88, 0.92)
YELLOW = (0.93, 0.70, 0.20)
LAMPS = {"red": (1.0, 0.16, 0.13), "yellow": (1.0, 0.72, 0.15), "green": (0.20, 0.92, 0.42)}
REACH = 78                                     # m, how far ahead is drawn
OURS = Path(__file__).with_name("model_y.npz")
NAMED = {"taxi": "cab", "bus": "bus", "truck": "truck", "emergency": "ambulance"}
USUAL = ["sedan", "coupe", "hybrid", "hatch", "classic", "wagon", "cuv", "suv", "minivan", "pickup", "van"]

STUDIO = """
// reflections of a photo studio: bright panels above, a glow at the horizon, a dark floor
vec3 studio(vec3 d, float rough) {
  float s = mix(.03, .35, rough);
  vec3 c = mix(vec3(.035, .04, .05), vec3(.26, .30, .38), smoothstep(-.15 - s, .55 + s, d.y));
  c += vec3(1.25, 1.30, 1.40) * smoothstep(.52 - s, .52 + s, d.y) * (1 - smoothstep(.34 - s, .34 + s, abs(d.x))) * (1 - rough * .6);
  c += vec3(.75, .85, 1.05) * (1 - smoothstep(.02, .10 + s, abs(abs(d.x) - .80))) * smoothstep(.05 - s, .18 + s, d.y) * (1 - smoothstep(.45, .62 + s, d.y)) * (1 - rough * .6);
  return c + vec3(.30, .36, .48) * exp(-pow((d.y - .04) * 9, 2)) * (1 - rough * .5);
}
"""
OURS_IN = """#version 330
uniform mat4 look; in vec3 at; in vec3 up; in vec3 tint; in vec4 finish;
out vec3 spot; out vec3 normal; out vec3 base; flat out vec4 k;
void main() { spot = at; normal = up; base = tint; k = finish; gl_Position = look * vec4(at, 1); }"""
OURS_OUT = "#version 330\n" + STUDIO + """
uniform vec3 eye; uniform vec3 paint; uniform float brake;
in vec3 spot; in vec3 normal; in vec3 base; flat in vec4 k; out vec4 colour;
// k: 1 paint, 2 tail light, 3 headlight; then how rough, how metallic, how much clear coat
void main() {
  vec3 n = normalize(normal), v = normalize(eye - spot); if (dot(n, v) < 0) n = -n;
  int kind = int(k.x + .5); vec3 c = kind == 1 ? paint : base; float nv = max(dot(n, v), 0);
  vec3 r = reflect(-v, n), key = normalize(vec3(-.45, .85, .35));
  float shade = smoothstep(-.02, .45, spot.y) * .5 + .5, sun = max(dot(n, key), 0);
  vec3 plain = c * (1 - k.z) * (vec3(.34, .37, .43) * (.5 + .5 * n.y) + vec3(.10) + vec3(.85, .83, .80) * sun);
  vec3 metal = c * k.z * (studio(r, max(k.y, .35)) * 1.9 + vec3(.5) * pow(nv, 1.5) + vec3(.45) * sun);
  c = (plain + metal) * shade + studio(r, k.y * .25) * (.045 + .955 * pow(1 - nv, 5)) * k.w * 1.3 * mix(.5, 1., shade);
  c += pow(max(dot(n, normalize(key + v)), 0), 260) * k.w * 1.2;
  if (kind == 2) c = mix(vec3(.55, .02, .02), vec3(1., .10, .07), brake) + c * .12;
  if (kind == 3) c = vec3(.93, .96, 1.);
  colour = vec4(c / (1 + .18 * c), 1);
}"""
MESH_IN = """#version 330
uniform mat4 look; uniform mat4 model; uniform vec3 size;
in vec3 at; in vec4 up; in vec2 uv; in vec4 finish;
out vec3 spot; out vec3 normal; out vec2 place; flat out float kind; out float shade;
void main() {
  vec4 p = model * vec4(at * size, 1); spot = p.xyz; normal = mat3(model) * (up.xyz / size);
  place = uv; kind = finish.x; shade = finish.y / 255; gl_Position = look * p;
}"""
LIGHTING = """
uniform vec3 eye; uniform vec3 back; uniform float reach;
vec3 lit(vec3 colour, vec3 n, vec3 spot, float gloss) {
  vec3 v = normalize(eye - spot); if (dot(n, v) < 0) n = -n;
  vec3 key = normalize(vec3(-.45, .85, .35)), rim = normalize(vec3(.6, .35, -.75));
  float sky = .5 + .5 * n.y, f = pow(1 - max(dot(n, v), 0), 4);
  vec3 light = vec3(.30, .32, .37) * sky + vec3(.12) + vec3(.80, .78, .74) * max(dot(n, key), 0) + vec3(.22, .28, .38) * max(dot(n, rim), 0);
  float shine = pow(max(dot(n, normalize(key + v)), 0), 70) * .9 + smoothstep(.1, .9, reflect(-v, n).y) * .16;
  return colour * light + gloss * (shine + f * .35);
}
vec3 far(vec3 colour, vec3 spot) { return mix(colour, back, smoothstep(reach * .45, reach, length(spot.xz - vec2(0)))); }
"""
MESH_OUT = "#version 330\n" + STUDIO + LIGHTING + """
uniform sampler2D sheet; uniform vec3 paint; uniform float brake;
in vec3 spot; in vec3 normal; in vec2 place; flat in float kind; in float shade; out vec4 colour;
void main() {
  vec4 t = texture(sheet, place); float painted = clamp((1 - t.a) * 255 / 127, 0, 1);
  int k = int(kind + .5); if (k == 5 && painted > .5) discard;
  vec3 plain = vec3(dot(t.rgb, vec3(.3, .6, .1))) * .75;
  vec3 c = mix(plain, paint * (.55 + .6 * t.g), painted); float gloss = mix(.25, .8, painted);
  if (k == 1) { c = vec3(.035, .040, .050); gloss = .9; }
  vec3 n = normalize(normal), v = normalize(eye - spot); if (dot(n, v) < 0) n = -n;
  c = lit(c * (.55 + .45 * shade), n, spot, gloss * .5);
  c += studio(reflect(-v, n), .12) * (.05 + .95 * pow(1 - max(dot(n, v), 0), 5)) * gloss * shade;
  if (k == 2) c = vec3(.80, .86, .95);
  if (k == 3) c = mix(vec3(.42, .05, .05), vec3(1, .13, .10), brake);
  colour = vec4(far(c, spot), 1);
}"""
LIMB_IN = """#version 330
uniform mat4 look; in vec3 at; in vec3 a; in vec3 b; in float r; in vec3 tint;
out vec3 spot; out vec3 normal; out vec3 paint;
void main() {
  vec3 y = b - a; float l = length(y); y = l > 1e-4 ? y / l : vec3(0, 1, 0);
  vec3 x = normalize(cross(abs(y.y) < .9 ? vec3(0, 1, 0) : vec3(1, 0, 0), y)), z = cross(x, y);
  vec3 ball = at; float end = step(0, at.y); mat3 turn = mat3(x, y, z);
  spot = mix(a, b, end) + turn * ball * r; normal = turn * ball; paint = tint; gl_Position = look * vec4(spot, 1);
}"""
LIMB_OUT = "#version 330\n" + LIGHTING + """
in vec3 spot; in vec3 normal; in vec3 paint; out vec4 colour;
void main() { colour = vec4(far(lit(paint, normalize(normal), spot, .12), spot), 1); }"""
FLAT_IN = """#version 330
uniform mat4 look; in vec3 at; in vec4 tint; in vec2 edge; out vec4 paint; out vec2 side; out vec3 spot;
void main() { paint = tint; side = edge; spot = at; gl_Position = look * vec4(at, 1); }"""
FLAT_OUT = """#version 330
uniform vec3 back; uniform float reach; in vec4 paint; in vec2 side; in vec3 spot; out vec4 colour;
void main() {
  float a = paint.a;
  if (side.y > .5) { float d = length(max(abs(vec2(side.x, side.y - 2)) - .45, 0)) / .55; a *= pow(1 - clamp(d, 0, 1), 1.6); }
  else a *= 1 - smoothstep(.80, 1., abs(side.x));
  colour = vec4(paint.rgb, a * (1 - smoothstep(reach * .5, reach, length(spot.xz))));
}"""
GROUND_OUT = """#version 330
uniform vec3 back; uniform vec3 ground; uniform float reach; in vec4 paint; in vec2 side; in vec3 spot; out vec4 colour;
void main() { colour = vec4(mix(ground, back, smoothstep(4., reach * .8, length(spot.xz - vec2(0, -8)))), 1); }"""


def view_matrix(eye, target, fov, aspect, near=0.3, far=250.0):
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, [0, 1, 0])
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    turn = np.eye(4)
    turn[0, :3], turn[1, :3], turn[2, :3] = s, u, -f
    turn[:3, 3] = -turn[:3, :3] @ eye
    k = 1 / math.tan(math.radians(fov) / 2)
    lens = np.array([[k / aspect, 0, 0, 0], [0, k, 0, 0], [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])
    return lens @ turn


def ball(rings=8, around=14):
    """A sphere whose middle ring is doubled, so the shader can pull it into a capsule."""
    levels = np.concatenate([np.linspace(-math.pi / 2, -1e-3, rings), np.linspace(1e-3, math.pi / 2, rings)])
    turn = np.linspace(0, 2 * math.pi, around, endpoint=False)
    points = np.array([[math.cos(v) * math.cos(t), math.sin(v), math.cos(v) * math.sin(t)] for v in levels for t in turn])
    i, j = np.meshgrid(np.arange(len(levels) - 1), np.arange(around), indexing="ij")
    a, b = i * around + j, i * around + (j + 1) % around
    return points.astype("f4"), np.stack([a, a + around, b, b, a + around, b + around], -1).astype("i4").ravel()


class Cars:
    """jaywalk's car models. cars.bin: length of the head, the head (JSON), then the numbers."""

    def __init__(self, ctx, program):
        folder = jaywalk_root() / "shared" / "cars"
        raw = gzip.decompress((folder / "cars.bin").read_bytes())
        size = struct.unpack_from("<I", raw)[0]
        self.head, self.raw, self.base = json.loads(raw[4:4 + size])["cars"], raw, 4 + size
        self.ctx, self.program, self.ready, self.sheets = ctx, program, {}, {}
        for name in "ab":
            picture = cv2.imread(str(folder / f"sheet_{name}.webp"), cv2.IMREAD_UNCHANGED)
            picture = cv2.cvtColor(picture, cv2.COLOR_BGRA2RGBA)
            sheet = ctx.texture(picture.shape[1::-1], 4, picture.tobytes())
            sheet.build_mipmaps()
            sheet.anisotropy = 8
            self.sheets[name] = sheet

    def size(self, name):
        return self.head[name]["size"][:3]

    def pick(self, o):
        if o["kind"] in NAMED:
            return NAMED[o["kind"]]
        here = np.array([o["length"], o["width"], o["height"]])
        return min(USUAL, key=lambda n: np.abs(np.array(self.size(n)) - here).sum())

    def model(self, name, fine):
        if (name, fine) not in self.ready:
            car, corners, indices, many = self.head[name], [], [], 0
            for p in car["parts" if fine else "far"]:
                n, o = p["corners"], self.base + p["at"]
                at = np.frombuffer(self.raw, "<i2", n * 4, o).reshape(n, 4)[:, :3] / 4000
                up = np.frombuffer(self.raw, "i1", n * 4, o + n * 8).reshape(n, 4) / 127
                uv = np.frombuffer(self.raw, "<u2", n * 2, o + n * 12).reshape(n, 2) / 65535
                finish = np.frombuffer(self.raw, "u1", n * 4, o + n * 16).reshape(n, 4).astype(float)
                if p["wheel"]:
                    at = at + car["hubs"][p["wheel"] - 1]
                if p["clear"]:
                    finish[:, 0] = 1
                corners.append(np.hstack([at, up, uv, finish]))
                indices.append(np.frombuffer(self.raw, "<u4", p["count"], o + n * 20) + many)
                many += n
            ctx = self.ctx
            self.ready[name, fine] = ctx.vertex_array(
                self.program, [(ctx.buffer(np.vstack(corners).astype("f4").tobytes()), "3f 4f 2f 4f", "at", "up", "uv", "finish")],
                ctx.buffer(np.concatenate(indices).astype("u4").tobytes()))
        return self.ready[name, fine]


class Ours:
    """Our own car, with real paint."""

    def __init__(self, ctx):
        with np.load(OURS) as f:
            corners = np.hstack([f["at"] / 8000, f["up"] / 127, f["tint"] / 255, f["look"] / [1, 255, 255, 255]])
            index, self.size = np.cumsum(f["steps"]), tuple(map(float, f["size"]))
        self.program = ctx.program(vertex_shader=OURS_IN, fragment_shader=OURS_OUT)
        self.array = ctx.vertex_array(self.program, [(ctx.buffer(corners.astype("f4").tobytes()), "3f 3f 3f 4f", "at", "up", "tint", "finish")],
                                      ctx.buffer(index.astype("u4").tobytes()))


class Flat:
    """Everything painted on the ground, collected as triangles."""

    def __init__(self):
        self.parts = []

    def ribbon(self, points, wide, colour, up=0.0, alpha=1.0, off=0.0):
        """points: n x 2 in the car's frame. alpha: one number, or one for each point."""
        p = np.asarray(points, float)
        if len(p) < 2:
            return
        d = np.gradient(p, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        side = np.column_stack([-d[:, 1], d[:, 0]])
        a = np.broadcast_to(np.asarray(alpha, float), len(p))
        rows = [np.hstack([gl(*(p + side * (off + s * wide / 2)).T, up), np.broadcast_to(colour, (len(p), 3)), a[:, None],
                           np.full((len(p), 1), s), np.zeros((len(p), 1))]) for s in (-1, 1)]
        l, r = rows
        self.parts.append(np.stack([l[:-1], r[:-1], l[1:], l[1:], r[:-1], r[1:]], 1).reshape(-1, 9))

    def shadow(self, x, y, yaw, length, width, alpha=0.5):
        c, s = math.cos(yaw), math.sin(yaw)
        rows = []
        for a, b in ((-1, -1), (-1, 1), (1, -1), (1, -1), (-1, 1), (1, 1)):
            u, v = a * length / 2, b * width / 2
            rows.append(np.r_[gl(x + u * c - v * s, y + u * s + v * c, 0.012), 0, 0, 0, alpha, a, b + 2])
        self.parts.append(np.array(rows))

    def corners(self):
        return np.vstack(self.parts).astype("f4") if self.parts else np.zeros((0, 9), "f4")


def between(points, along, a, b):
    """The part of a line from a to b metres along it."""
    a, b = max(a, along[0]), min(b, along[-1])
    if b - a < 0.05:
        return np.zeros((0, 2))
    inside = (along > a) & (along < b)
    ends = [[np.interp(t, along, points[:, 0]), np.interp(t, along, points[:, 1])] for t in (a, b)]
    return np.vstack([ends[0], points[inside], ends[1]])


def resample(points, step=1.0):
    p = np.asarray(points, float).reshape(-1, 2)
    if len(p) < 2:
        return p, np.zeros(len(p))
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    keep = np.r_[True, np.diff(s) > 1e-6]
    p, s = p[keep], s[keep]
    t = np.arange(0, s[-1], step)
    return np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]), t


class Screen:
    def __init__(self, size, sharp=8, settings=None):
        self.size, self.settings = size, settings or Settings()
        ctx = self.ctx = self._context()
        self.mesh = ctx.program(vertex_shader=MESH_IN, fragment_shader=MESH_OUT)
        self.limb = ctx.program(vertex_shader=LIMB_IN, fragment_shader=LIMB_OUT)
        self.flat = ctx.program(vertex_shader=FLAT_IN, fragment_shader=FLAT_OUT)
        self.floor = ctx.program(vertex_shader=FLAT_IN, fragment_shader=GROUND_OUT)
        self.cars, self.ours = Cars(ctx, self.mesh), Ours(ctx)
        points, index = ball()
        self.ball, self.ball_index = ctx.buffer(points.tobytes()), ctx.buffer(index.tobytes())
        far = 260
        ground = np.array([[a * far, -0.01, b * far, 0, 0, 0, 1, 0, 0] for a, b in ((-1, -1), (1, -1), (-1, 1), (-1, 1), (1, -1), (1, 1))], "f4")
        self.ground = ctx.vertex_array(self.floor, [(ctx.buffer(ground.tobytes()), "3f 24x", "at")])
        sharp = min(sharp, ctx.max_samples)
        self.canvas = ctx.framebuffer([ctx.renderbuffer(size, 3, samples=sharp)], ctx.depth_renderbuffer(size, samples=sharp))
        self.out = ctx.simple_framebuffer(size, 3)
        unit = size[1] / 460
        make = lambda s, bold=False: pygame.font.SysFont("segoeui,dejavusans", max(9, round(s * unit)), bold=bold)
        self.unit, self.big, self.small, self.words = unit, make(74), make(20), make(23, True)
        self.road, self.along, self.steps, self.turned = None, {}, {}, 0.0
        self.trails, self.menu = Trails(), Menu(self.settings, unit)
        y, x = np.mgrid[0:size[1], 0:size[0]] / unit
        self.dim = (1 - 0.5 * np.clip(1 - np.hypot(x / 260, y / 190), 0, 1) - 0.35 * np.clip(1 - np.hypot((size[0] / unit - x) / 230, y / 110), 0, 1))[..., None]

    @staticmethod
    def _context():
        try:
            return moderngl.create_standalone_context()
        except Exception:
            return moderngl.create_standalone_context(backend="egl")      # Linux without a display

    # ---------- the road ----------
    def lines(self, flat, road, pose):
        if road is not self.road:                        # a new drive, maybe in another city
            self.road, self.along = road, {}
        s, c = math.sin(pose["yaw"]), math.cos(pose["yaw"])
        turn, here, drawn = np.array([[s, c], [-c, s]]), np.array([pose["x"], pose["z"]]), set()
        for lane, points in zip(road.lanes, road.points):
            middle = (points["centre"] - here) @ turn
            near = np.flatnonzero((np.hypot(*middle.T) < REACH + 4) & (middle[:, 0] > -14))
            if len(near) < 2:
                continue
            part = slice(near[0], near[-1] + 1)
            for name in ("left", "right"):
                key = lane["id"], name
                if key not in self.along:              # metres from the lane's start, so dashes stay put on the road
                    self.along[key] = np.r_[0, np.cumsum(np.hypot(*np.diff(points[name], axis=0).T))]
                # neighbours share a line: draw it once
                spots = np.round(points[name][part] / 0.7).astype(int)
                mark = tuple(spots[len(spots) // 2])
                if any((mark[0] + i, mark[1] + j) in drawn for i in (-1, 0, 1) for j in (-1, 0, 1)):
                    continue
                drawn.update(map(tuple, spots))
                self.line(flat, lane[name + "_type"], (points[name][part] - here) @ turn, self.along[key][part])

    @staticmethod
    def line(flat, kind, p, along):
        if kind == "centre":
            for off in (-0.11, 0.11):
                flat.ribbon(p, 0.13, YELLOW, 0.005, 0.95, off)
        elif kind == "lane":
            for n in range(int(along[0] // 9), int(along[-1] // 9) + 1):
                flat.ribbon(between(p, along, n * 9, n * 9 + 3), 0.16, WHITE, 0.005, 0.95)
        elif kind in ("curb", "edge", "none", None):
            flat.ribbon(p, 0.22, (0.40, 0.42, 0.47), 0.005, 0.9)
        else:
            flat.ribbon(p, 0.12, WHITE, 0.005, 0.6)

    # ---------- people ----------
    def person(self, limbs, o, phase, tint):
        """Capsules between joints. phase: where in the stride, in radians."""
        k, moving = o["height"] / 1.75 if o["height"] > 0.8 else 1.0, min(1.0, o["speed"] / 1.2)
        c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
        at = lambda f, r, u: gl(o["x"] + (f * c - r * s) * k, o["y"] + (f * s + r * c) * k, u * k)
        dark = tuple(v * 0.62 for v in tint)
        add = lambda a, b, r, colour=tint: limbs.append(np.r_[at(*a), at(*b), r * k, colour])
        for side in (-1, 1):
            swing = math.sin(phase + (math.pi if side > 0 else 0)) * 0.42 * moving
            bend = max(0.0, math.cos(phase + (math.pi if side > 0 else 0))) * 0.55 * moving
            knee = (0.44 * math.sin(swing), side * 0.10, 0.90 - 0.44 * math.cos(swing))
            foot = (knee[0] - 0.42 * math.sin(bend - swing), side * 0.10, knee[2] - 0.42 * math.cos(bend - swing))
            add((0, side * 0.09, 0.90), knee, 0.082, dark)
            add(knee, foot, 0.062, dark)
            add(foot, (foot[0] + 0.13, foot[1], foot[2] - 0.01), 0.050, dark)
            elbow = (-0.27 * math.sin(swing), side * 0.235, 1.38 - 0.27 * math.cos(swing))
            hand = (elbow[0] + 0.25 * math.sin(0.35 * moving - swing), side * 0.235, elbow[2] - 0.25 * math.cos(0.35 * moving - swing))
            add((0, side * 0.19, 1.39), elbow, 0.055)
            add(elbow, hand, 0.045)
            add((0, side * 0.075, 0.98), (0, side * 0.105, 1.36), 0.112)
        add((0, 0, 1.46), (0.01, 0, 1.56), 0.052)
        add((0.015, 0, 1.63), (0.015, 0, 1.68), 0.098)

    def cyclist(self, limbs, o, phase, tint):
        c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
        at = lambda f, r, u: gl(o["x"] + f * c - r * s, o["y"] + f * s + r * c, u)
        metal = (0.42, 0.45, 0.52)
        add = lambda a, b, r, colour=tint: limbs.append(np.r_[at(*a), at(*b), r, colour])
        for hub in (-0.52, 0.52):
            ring = [(hub + 0.33 * math.cos(t), 0, 0.35 + 0.33 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)]
            for a, b in zip(ring, ring[1:]):
                add(a, b, 0.022, (0.10, 0.10, 0.12))
        for a, b in (((-0.52, 0, 0.35), (-0.08, 0, 0.32)), ((-0.08, 0, 0.32), (-0.20, 0, 0.90)), ((-0.17, 0, 0.78), (0.38, 0, 0.85)),
                     ((-0.08, 0, 0.32), (0.38, 0, 0.80)), ((0.52, 0, 0.35), (0.37, 0, 1.0)), ((0.40, -0.24, 1.02), (0.40, 0.24, 1.02))):
            add(a, b, 0.022, metal)
        for side in (-1, 1):
            t = phase + (math.pi if side > 0 else 0)
            foot = (-0.08 + 0.16 * math.cos(t), side * 0.10, 0.32 + 0.16 * math.sin(t))
            knee = ((foot[0] - 0.20) / 2 + 0.24, side * 0.11, (foot[2] + 0.94) / 2 + 0.10)
            add((-0.20, side * 0.08, 0.96), knee, 0.078, tuple(v * 0.62 for v in tint))
            add(knee, foot, 0.058, tuple(v * 0.62 for v in tint))
            add((-0.17, side * 0.07, 1.02), (0.10, side * 0.10, 1.40), 0.105)
            add((0.12, side * 0.19, 1.42), (0.40, side * 0.22, 1.05), 0.048)
        add((0.17, 0, 1.50), (0.22, 0, 1.60), 0.05)
        add((0.24, 0, 1.66), (0.25, 0, 1.70), 0.105, (0.80, 0.83, 0.88))

    # ---------- one picture ----------
    def draw(self, state, path=None, driver="FSD", turn="", braking=False, lead=None, notes=(), menu=0.0):
        """path: the network's own plan (n x 2), or None to show the route. lead: number of the car in front in state.objects.
        menu: 0 to 1, how far the settings are open."""
        ctx, flat, limbs, models = self.ctx, Flat(), [], []
        eye = gl(-10.8, -self.turned * 0.25, 5.3)
        air = Air(eye, self.settings.color)
        colour = state.light["colour"] if state.light else None
        stop = state.light["distance"] if colour in ("red", "yellow") and state.light["distance"] > 0 else 1e9
        if lead is not None:
            o = state.objects[lead]
            stop = min(stop, max(0.0, o["x"] - o["length"] / 2 - 1.5))
        self.lines(flat, state.road, state.pose)
        way = np.asarray(state.route if path is None else path, float).reshape(-1, 2)
        self.trails.tick(state.time, state.speed)
        self.trails.trail(self.settings.trail, flat, air, way, state.speed, stop)
        self.trails.turn(flat, air, state.route)
        flat.shadow(0, 0, 0, 6.2, 3.1, 0.8)
        if colour:
            self.light(flat, limbs, state, colour)

        for n, o in enumerate(state.objects):
            x, y = o["x"], o["y"]
            if not -14 < x < REACH or abs(y) > 45:
                continue
            if o["kind"] in ("person", "cyclist"):
                # a stride is about 1.5 m, a turn of the pedals about 5 m
                was = self.steps.get(o["id"], (o["id"] * 1.7, state.time))
                step = o["speed"] * max(0.0, min(0.5, state.time - was[1])) * 2 * math.pi / (1.5 if o["kind"] == "person" else 5.0)
                self.steps[o["id"]] = was = (was[0] + step, state.time)
                in_way = 0 < x < 25 and abs(y) < 3
                tint = (1.0, 0.62, 0.22) if in_way else (0.66, 0.70, 0.78)
                (self.person if o["kind"] == "person" else self.cyclist)(limbs, o, was[0], tint)
                flat.shadow(x, y, o["yaw"], 1.0 if o["kind"] == "person" else 2.3, 0.9, 0.5)
            else:
                paint = tuple(0.12 + 0.75 * v for v in self.settings.color) if n == lead else (0.62, 0.50, 0.24) if o["kind"] == "taxi" else (0.40, 0.42, 0.46)
                models.append((self.cars.pick(o), o, paint, 0.0))
                flat.shadow(x, y, o["yaw"], o["length"] * 1.28, o["width"] * 1.6, 0.62)
        wide, high = self.size
        # leans a little into turns, like looking where it goes
        bend = np.clip(np.interp(18, way[:, 0], way[:, 1]) if len(way) > 2 and way[-1, 0] > 18 and (np.diff(way[:, 0]) > 0).all() else 0, -6, 6)
        self.turned += (bend - self.turned) * 0.08
        aside = np.eye(4)
        aside[0, 3] = 0.46 * menu                        # the road moves over to make room for the settings
        look = (aside @ view_matrix(eye, gl(9.0, self.turned * 0.35, 0.0), 40, wide / high)).T.astype("f4").tobytes()
        for program in (self.mesh, self.limb, self.flat, self.floor, self.ours.program):
            for name, value in (("look", look), ("eye", eye.astype("f4").tobytes()), ("back", BACK.astype("f4").tobytes()), ("reach", struct.pack("f", REACH)),
                                ("ground", GROUND.astype("f4").tobytes())):
                if name in program:
                    program[name].write(value)
        self.canvas.use()
        ctx.clear(*BACK)
        ctx.enable(moderngl.DEPTH_TEST)
        self.ground.render()
        self.see_through(flat.corners())
        for name, o, paint, brake in models:
            c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
            spot = gl(o["x"], o["y"])
            place = np.array([[c, 0, -s, spot[0]], [0, 1, 0, 0], [s, 0, c, spot[2]], [0, 0, 0, 1]], "f4")
            size = np.array([o["width"], o["height"], o["length"]]) / np.array(self.cars.size(name))[[1, 2, 0]]
            self.mesh["model"].write(place.T.tobytes())
            self.mesh["size"].write(size.astype("f4").tobytes())
            self.mesh["paint"], self.mesh["brake"] = paint, brake
            self.cars.sheets[self.cars.head[name]["sheet"]].use(0)
            self.cars.model(name, math.hypot(o["x"], o["y"]) < 32).render()
        if limbs:
            made = ctx.buffer(np.array(limbs, "f4").tobytes())
            array = ctx.vertex_array(self.limb, [(self.ball, "3f", "at"), (made, "3f 3f 1f 3f/i", "a", "b", "r", "tint")], self.ball_index)
            array.render(instances=len(limbs))
            array.release(), made.release()
        self.ours.program["paint"], self.ours.program["brake"] = PAINTS[self.settings.paint], float(braking)
        self.ours.array.render()
        self.see_through(air.corners())                  # after the cars, so cars in front still cover it
        ctx.copy_framebuffer(self.out, self.canvas)
        picture = np.frombuffer(self.out.read(components=3), np.uint8).reshape(high, wide, 3)[::-1]
        panel = pygame.image.frombuffer(self.glow(picture).tobytes(), self.size, "RGB")
        if menu < 1:
            self.text(panel, state, driver, turn, colour, notes, 1 - menu)
        if menu > 0:
            self.menu.draw(panel, menu)
        return panel

    def see_through(self, corners):
        """Draw see-through triangles that hide nothing behind them."""
        if not len(corners):
            return
        ctx = self.ctx
        self.canvas.depth_mask = False
        self.canvas.use()                                # the mask only counts from the next use()
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        made = ctx.buffer(corners.tobytes())
        array = ctx.vertex_array(self.flat, [(made, "3f 4f 2f", "at", "tint", "edge")])
        array.render()
        array.release(), made.release()
        ctx.disable(moderngl.BLEND)
        self.canvas.depth_mask = True
        self.canvas.use()

    def glow(self, picture):
        """Bright things shine a little, and the corners with words in them are darker."""
        wide, high = self.size
        small = cv2.resize(picture, (wide // 4, high // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
        light = cv2.GaussianBlur(np.maximum(small - 90, 0), (0, 0), 6 * self.unit)
        light = cv2.resize(light, (wide, high), interpolation=cv2.INTER_LINEAR)
        return np.clip((picture + light * 0.55) * self.dim, 0, 255).astype(np.uint8)

    def light(self, flat, limbs, state, colour):
        """The stop line and a small traffic light beside it."""
        way = np.asarray(state.route, float).reshape(-1, 2)
        far = state.light["distance"]
        p, t = resample(way)
        if len(p) < 3 or not 0 < far < min(REACH, t[-1]):
            return
        n = int(np.clip(np.searchsorted(t, far), 1, len(p) - 1))
        ahead = p[n] - p[n - 1]
        ahead /= np.linalg.norm(ahead) + 1e-9
        side = np.array([-ahead[1], ahead[0]])
        bar = p[n] + side * np.linspace(-1.6, 1.6, 6)[:, None]
        flat.ribbon(bar, 0.45, LAMPS[colour] if colour != "green" else WHITE, 0.018, 0.95)
        post = p[n] + side * 2.9 + ahead * 0.5
        limbs.append(np.r_[gl(*post, 0.0), gl(*post, 2.5), 0.05, (0.34, 0.36, 0.40)])
        limbs.append(np.r_[gl(*post, 2.55), gl(*post, 3.35), 0.24, (0.10, 0.10, 0.12)])
        for name, up in (("red", 3.32), ("yellow", 2.95), ("green", 2.58)):
            lamp = post - ahead * 0.17
            tint = tuple(v * 1.5 for v in LAMPS[name]) if name == colour else tuple(v * 0.20 for v in LAMPS[name])
            limbs.append(np.r_[gl(*lamp, up), gl(*lamp, up), 0.135, tint])

    def text(self, panel, state, driver, turn, colour, notes, shown=1.0):
        if shown < 1:                                    # fades out as the settings open
            words = pygame.Surface(self.size, pygame.SRCALPHA)
            self.text(words, state, driver, turn, colour, notes)
            words.set_alpha(round(255 * shown))
            panel.blit(words, (0, 0))
            return
        u, wide = self.unit, self.size[0]
        ours = tuple(round(255 * (0.25 + 0.75 * v)) for v in self.settings.color)
        edge = round(24 * u)
        speed = self.big.render(f"{state.speed * 2.237:.0f}", True, (246, 248, 252))
        panel.blit(speed, (edge, round(4 * u)))
        panel.blit(self.small.render("mph", True, (150, 156, 168)), (edge + speed.get_width() + round(8 * u), round(56 * u)))
        y = round(98 * u)
        for words, tint in [(driver, ours if driver == "FSD" else (168, 174, 186)), *((n, (255, 190, 90)) for n in notes)]:
            panel.blit(self.words.render(words, True, tint), (edge, y))
            y += round(30 * u)
        if turn:
            label = self.words.render(turn, True, (236, 240, 247))
            panel.blit(label, (wide - edge - label.get_width(), round(22 * u)))
        if colour:
            tint = tuple(round(255 * v) for v in LAMPS[colour])
            spot = wide - edge - round(9 * u), round(68 * u)
            pygame.draw.circle(panel, tint, spot, round(9 * u))
            far = self.small.render(f"{max(0, state.light['distance']) * 3.28:.0f} ft", True, (190, 196, 208))
            panel.blit(far, (spot[0] - round(18 * u) - far.get_width(), spot[1] - far.get_height() // 2))


def fake_state(**now):
    """For tests: a state with only what the screen reads."""
    return SimpleNamespace(**{"light": None, "objects": [], "route": [], "speed": 0.0, "time": 0.0, **now})
