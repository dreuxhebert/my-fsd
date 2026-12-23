"""The in-car FSD screen (3D lane/car view plus navigation map), drawn with pygame and warped onto the dashboard.
Used by car.cockpit.
"""
import math
import cv2
import numpy as np
import pygame

W, H = 760, 460
SIZES = {"split": 340, "car": W, "map": 0}
TILT = math.radians(24)
BLUE = (60, 140, 255)

def load_lanes(world_map):
    lines = []
    for w in world_map.generate_waypoints(3.0):
        if w.is_junction:
            continue
        place = w.transform.location
        yaw = math.radians(w.transform.rotation.yaw)
        fx, fy = math.cos(yaw), math.sin(yaw)
        for side in (-1, 1):
            x = place.x - fy * side * w.lane_width / 2
            y = place.y + fx * side * w.lane_width / 2
            lines.append([x, y, x + fx * 2, y + fy * 2])
    return np.array(lines)

def to_car(points, here):
    yaw = math.radians(here.rotation.yaw)
    away = np.asarray(points, dtype=float).reshape(-1, 2) - [here.location.x, here.location.y]
    ahead = away @ np.array([math.cos(yaw), math.sin(yaw)])
    side = away @ np.array([-math.sin(yaw), math.cos(yaw)])
    return np.column_stack([ahead, side])

def project(spots, wide, up=0.0):
    a = spots[:, 0] + 10
    h = 6 - up
    depth = a * math.cos(TILT) + h * math.sin(TILT)
    down = h * math.cos(TILT) - a * math.sin(TILT)
    zoom = 330 + (wide - 340) * 0.2
    return np.column_stack([wide / 2 + zoom * spots[:, 1] / depth, 300 + zoom * down / depth])

# car mesh as slices from back to front: x, body half-width, body height, roof half-width, roof height
SLICES = np.array([
    [-2.35, 0.76, 0.90, 0.66, 0.95],
    [-2.05, 0.88, 0.98, 0.74, 1.08],
    [-1.30, 0.93, 0.99, 0.64, 1.28],
    [-0.50, 0.94, 0.97, 0.60, 1.43],
    [0.25, 0.94, 0.95, 0.60, 1.42],
    [1.05, 0.94, 0.92, 0.68, 1.06],
    [1.35, 0.93, 0.90, 0.78, 0.95],
    [2.00, 0.88, 0.78, 0.70, 0.82],
    [2.35, 0.70, 0.58, 0.52, 0.62],
])
GLASS = (38, 42, 52)
LIGHT = np.array([-0.45, -0.35, 0.82])

def build_car():
    """Slices -> 3D faces as (corners, outward normal, part)."""
    faces = []
    for n in range(len(SLICES) - 1):
        a, b = SLICES[n], SLICES[n + 1]
        cabin = 1 <= n <= 5
        for s in (-1, 1):
            faces.append(([[a[0], s * a[1] * 0.96, 0.25], [b[0], s * b[1] * 0.96, 0.25],
                           [b[0], s * b[1], b[2]], [a[0], s * a[1], a[2]]], "body"))
            faces.append(([[a[0], s * a[1], a[2]], [b[0], s * b[1], b[2]],
                           [b[0], s * b[3], b[4]], [a[0], s * a[3], a[4]]], "glass" if cabin else "body"))
        faces.append(([[a[0], -a[3], a[4]], [b[0], -b[3], b[4]], [b[0], b[3], b[4]], [a[0], a[3], a[4]]],
                      "glass" if cabin else "body"))
    b = SLICES[0]
    faces.append(([[b[0], -b[1], 0.25], [b[0], b[1], 0.25], [b[0], b[1], b[2]], [b[0], b[3], b[4]],
                   [b[0], -b[3], b[4]], [b[0], -b[1], b[2]]], "body"))
    for s in (-1, 1):
        faces.append(([[-2.37, s * 0.74, 0.74], [-2.37, s * 0.34, 0.74], [-2.37, s * 0.34, 0.84], [-2.37, s * 0.74, 0.88]], "lamp"))
        for x in (-1.42, 1.45):
            ring = [[x + 0.34 * math.cos(t), s * 0.955, 0.34 + 0.34 * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 9)[:-1]]
            faces.append((ring, "tire"))
    f = SLICES[-1]
    faces.append(([[f[0], -f[1], 0.25], [f[0], f[1], 0.25], [f[0], f[1], f[2]], [f[0], -f[1], f[2]]], "body"))

    ready = []
    for corners, part in faces:
        corners = np.array(corners, dtype=float)
        facing = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        facing /= np.linalg.norm(facing) + 1e-9
        if facing @ (corners.mean(0) - [0, 0, 0.6]) < 0:
            facing = -facing
        ready.append((corners, facing, part))
    return ready

CAR = build_car()
# faces packed into flat arrays so the whole car transforms in one numpy op
COUNTS = [len(corners) for corners, _, _ in CAR]
POINTS = np.vstack([corners for corners, _, _ in CAR])
FACING = np.array([facing for _, facing, _ in CAR])
PARTS = [part for _, _, part in CAR]
STARTS = np.concatenate([[0], np.cumsum(COUNTS)[:-1]])
NUDGE = np.array([0.3 if part in ("lamp", "tire") else 0.0 for part in PARTS])
EYE = np.array([-10.0, 0.0, 6.0])

def draw_car(panel, wide, ahead, side, turn, size, color, braking=False):
    c, s = math.cos(turn), math.sin(turn)
    p = POINTS * [size[0] / 2.35, size[1] / 0.94, size[2] / 1.43]
    spots = np.column_stack([ahead + p[:, 0] * c - p[:, 1] * s, side + p[:, 0] * s + p[:, 1] * c, p[:, 2]])
    out = np.column_stack([FACING[:, 0] * c - FACING[:, 1] * s, FACING[:, 0] * s + FACING[:, 1] * c, FACING[:, 2]])
    middles = np.add.reduceat(spots, STARTS) / np.array(COUNTS)[:, None]
    to_eye = EYE - middles
    visible = (out * to_eye).sum(1) > 0
    far = np.sqrt((to_eye ** 2).sum(1)) - NUDGE
    glow = (0.62 + 0.38 * np.maximum(out @ LIGHT, 0)).tolist()
    flat = project(spots, wide, spots[:, 2]).tolist()
    paints = {"body": color, "glass": GLASS, "tire": (22, 22, 24)}
    lamp = (255, 45, 45) if braking else (170, 30, 35)
    for n in np.argsort(-far):
        if visible[n]:
            part = PARTS[n]
            paint = lamp if part == "lamp" else [v * glow[n] for v in paints[part]]
            pygame.draw.polygon(panel, paint, flat[STARTS[n]:STARTS[n] + COUNTS[n]])

def draw_car_view(wide, here, lanes, cars, path, plan, speed, fsd, braking, lead, sees, font):
    vis = pygame.Surface((wide, H))
    vis.fill((18, 19, 23))
    near = lanes[np.abs(lanes[:, :2] - [here.location.x, here.location.y]).max(1) < 70]
    start, end = to_car(near[:, :2], here), to_car(near[:, 2:], here)
    keep = (start[:, 0] > -6) & (end[:, 0] > -6)
    for p, q in zip(project(start[keep], wide).tolist(), project(end[keep], wide).tolist()):
        pygame.draw.line(vis, (150, 152, 160), p, q, 2)
    if plan is not None or len(path) > 1:
        # the network's plan when available, otherwise the route
        line = np.vstack([[0.0, 0.0], plan]) if plan is not None else to_car(path[:25], here)
        line = line[line[:, 0] > -2]
        if len(line) > 1:
            pygame.draw.lines(vis, BLUE if fsd else (90, 92, 100), False, project(line, wide).tolist(), 9)

    found = [(0, 0, 0, (2.35, 0.94, 1.43), (235, 237, 242), braking)]
    for n, (place, size, _) in enumerate(cars):
        ahead, side = to_car([place.location.x, place.location.y], here)[0]
        if -5 < ahead < 60 and abs(side) < 25:
            turn = math.radians(place.rotation.yaw - here.rotation.yaw)
            color = (105, 150, 225) if n == lead else (128, 133, 146)
            found.append((ahead, side, turn, (size.x, size.y, size.z * 2), color, False))
    found = sorted(found, key=lambda f: math.hypot(f[0], f[1]))[:12]
    for one in sorted(found, key=lambda f: -f[0]):
        draw_car(vis, wide, *one)
    vis.blit(font.render(f"{speed:.0f} mph", True, (255, 255, 255)), (18, 14))
    vis.blit(font.render("FSD" if fsd else "Manual", True, BLUE if fsd else (140, 140, 150)), (18, 48))
    for n, words in enumerate(sees):
        vis.blit(font.render(words, True, (255, 190, 90)), (18, 82 + n * 34))
    return vis

def draw_nav(wide, here, roads, path, goal, text, font):
    nav = pygame.Surface((wide, H))
    nav.fill((34, 36, 42))
    middle = wide / 2

    def to_map(points):
        p = to_car(points, here)
        return np.column_stack([middle + p[:, 1] * 2, 330 - p[:, 0] * 2])

    close = roads[np.abs(roads - [here.location.x, here.location.y]).max(1) < 280]
    for p in to_map(close).tolist():
        pygame.draw.circle(nav, (88, 91, 102), p, 6)
    if len(path) > 1:
        pygame.draw.lines(nav, BLUE, False, to_map(path).tolist(), 7)
    flag = np.clip(to_map([goal.x, goal.y])[0], 12, [max(wide - 12, 12), H - 12]).tolist()
    pygame.draw.circle(nav, (235, 70, 70), flag, 9)
    pygame.draw.polygon(nav, (255, 255, 255), [(middle, 316), (middle - 10, 342), (middle + 10, 342)])
    nav.blit(font.render(text, True, (255, 255, 255)), (18, 14))
    return nav

def draw_screen(split, here, lanes, roads, cars, path, plan, goal, speed, fsd, braking, lead, sees, text, font):
    split = int(round(split))
    panel = pygame.Surface((W, H))
    if split > 0:
        panel.blit(draw_car_view(split, here, lanes, cars, path, plan, speed, fsd, braking, lead, sees, font), (0, 0))
    if split < W:
        panel.blit(draw_nav(W - split, here, roads, path, goal, text, font), (split, 0))
    if split == 0:
        panel.blit(font.render(f"{speed:.0f} mph", True, (255, 255, 255)), (18, 48))
    if split == W:
        panel.blit(font.render(text, True, (255, 255, 255)), (W - 170, 14))
    pygame.draw.rect(panel, (5, 5, 6), (0, 0, W, H), 10)
    return panel

def put_in_car(frame, panel, look, tilt):
    turn, up = math.radians(look), math.radians(tilt)
    corners = []
    for side, down in [(0.163, 0.127), (0.548, 0.127), (0.548, 0.36), (0.163, 0.36)]:
        level = 0.65 * math.cos(turn) + side * math.sin(turn)
        ahead = level * math.cos(up) - down * math.sin(up)
        below = level * math.sin(up) + down * math.cos(up)
        across = -0.65 * math.sin(turn) + side * math.cos(turn)
        if ahead < 0.1:
            return frame
        corners.append([640 + 640 * across / ahead, 360 + 640 * below / ahead])
    shape = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]), np.float32(corners))
    picture = np.ascontiguousarray(pygame.surfarray.array3d(panel).swapaxes(0, 1))
    size = (frame.shape[1], frame.shape[0])
    moved = cv2.warpPerspective(picture, shape, size, flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), shape, size)
    frame[mask > 127] = moved[mask > 127]
    return frame
