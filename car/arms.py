"""The driver you see in first person: simple cartoon arms holding a steering wheel, drawn over the camera picture.
Used by car.cockpit. Only touches the view on your monitor, never the 4 driving cameras or the recordings.
"""
import math
import cv2
import numpy as np

# colors, RGB
SKIN = (222, 178, 146)
SHIRT = (52, 104, 190)
PANTS = (62, 64, 72)
RUBBER = (34, 35, 39)

DRAW_WHEEL = True        # False: hands only, on the car's own wheel
# Points are (m ahead, m right, m down) from the driver's eyes. Move CENTER / RADIUS to line up with the car's wheel.
CENTER = np.array([0.47, 0.0, 0.31])
RADIUS = 0.18
LEAN = math.radians(25)  # how far the top of the wheel tips away from the driver
TURN = 120               # degrees the wheel turns at full steering
GRIP = 38                # hands sit this many degrees above 3 and 9 o'clock

RIGHT = np.array([0.0, 1.0, 0.0])
UP = np.array([math.sin(LEAN), 0.0, -math.cos(LEAN)])
BACK = np.array([-math.cos(LEAN), 0.0, -math.sin(LEAN)])     # out of the wheel, toward the driver
SHADES = [(1.0, 0.62), (0.9, 0.76), (0.74, 0.88), (0.54, 0.97), (0.32, 1.05)]    # size, brightness: edge to highlight

def rim(angle, out=0.0, back=0.0):
    """A point on the wheel. angle: degrees counterclockwise from 3 o'clock."""
    t = math.radians(angle)
    return CENTER + (RADIUS + out) * (math.cos(t) * RIGHT + math.sin(t) * UP) + back * BACK

def bend(points, sizes, steps):
    """Smooth curve through 2 or 3 points, with the thickness blended along it."""
    t = np.linspace(0, 1, steps)[:, None]
    p = [np.asarray(q, dtype=float) for q in points]
    if len(p) == 2:
        line = p[0] * (1 - t) + p[1] * t
    else:
        line = p[0] * (1 - t) ** 2 + p[1] * 2 * t * (1 - t) + p[2] * t ** 2
    return line, np.interp(t[:, 0], np.linspace(0, 1, len(sizes)), sizes)

def tube(frame, line, sizes, color, look, tilt):
    """Draw a rounded, shaded tube. Same camera math as screen.put_in_car."""
    turn, up = math.radians(look), math.radians(tilt)
    level = line[:, 0] * math.cos(turn) + line[:, 1] * math.sin(turn)
    across = -line[:, 0] * math.sin(turn) + line[:, 1] * math.cos(turn)
    ahead = level * math.cos(up) - line[:, 2] * math.sin(up)
    below = level * math.sin(up) + line[:, 2] * math.cos(up)
    high, wide = frame.shape[:2]
    zoom = wide / 2 / np.maximum(ahead, 0.1)        # 90 degree field of view
    x, y, r = wide / 2 + across * zoom, high / 2 + below * zoom, sizes * zoom
    near = (ahead > 0.1) & (x + r > 0) & (x - r < wide) & (y + r > 0) & (y - r < high)
    pieces = [n for n in range(len(x) - 1) if (near[n] or near[n + 1]) and min(ahead[n], ahead[n + 1]) > 0.1]
    for size, bright in SHADES:
        paint = [min(255, c * bright) for c in color]
        edge = cv2.LINE_AA if size == 1 else cv2.LINE_8     # smooth only the outline, it's slow
        shift = r * (1 - size) * 0.55       # light comes from the upper left
        spots = np.round(np.column_stack([x - shift * 0.5, y - shift]) * 16).astype(int).tolist()
        for n in pieces:
            thick = max(1, int(round((r[n] + r[n + 1]) * size)))
            cv2.line(frame, spots[n], spots[n + 1], paint, thick, edge, 4)

def draw_wheel(frame, spin, look, tilt):
    hub = CENTER - 0.03 * BACK
    for angle in (0, 180, 270):
        tube(frame, *bend([hub, rim(angle + spin)], [0.022, 0.013], 5), RUBBER, look, tilt)
    tube(frame, *bend([hub - 0.03 * RIGHT, hub + 0.03 * RIGHT], [0.05, 0.05], 2), RUBBER, look, tilt)
    ring = np.array([rim(a) for a in np.linspace(0, 360, 49)])
    tube(frame, ring, np.full(len(ring), 0.0145), RUBBER, look, tilt)

def draw_arm(frame, side, spin, look, tilt):
    """side: -1 left arm, 1 right arm."""
    rest = GRIP if side > 0 else 180 - GRIP
    at = rest + spin
    palm = rim(at, 0.012, 0.022)
    moved = palm - rim(rest, 0.012, 0.022)
    elbow = np.array([0.17, side * 0.29, 0.43]) + moved * 0.35
    wrist = palm + (elbow - palm) * 0.17
    middle = (wrist + elbow) / 2 + [0.0, side * 0.025, 0.01]

    # fingers go over the rim first, so the palm covers where they start
    for step in (-9, 0, 9):
        finger = [rim(at + step, 0.02, 0.014), rim(at + step, 0.012, -0.022), rim(at + step, -0.012, -0.018)]
        tube(frame, *bend(finger, [0.0125, 0.0115], 5), SKIN, look, tilt)
    if DRAW_WHEEL:       # the rim passes in front of the fingertips
        arc = np.array([rim(a) for a in np.linspace(at - 18, at + 18, 7)])
        tube(frame, arc, np.full(len(arc), 0.0145), RUBBER, look, tilt)

    # forearm and hand are one piece, so there's no seam at the wrist
    arm, thick = bend([elbow, middle, wrist], [0.043, 0.036, 0.025], 14)
    hand = np.array([palm, rim(at - 6, 0.01, 0.02), rim(at + 6, 0.01, 0.02)])
    tube(frame, np.vstack([arm, hand]), np.append(thick, [0.029, 0.028, 0.028]), SKIN, look, tilt)
    tube(frame, arm[:12], thick[:12] + 0.007, SHIRT, look, tilt)
    thumb = [rim(at, 0.0, 0.03), rim(at + side * 6, -0.014, 0.026), rim(at + side * 15, -0.012, 0.016)]
    tube(frame, *bend(thumb, [0.014, 0.011], 5), SKIN, look, tilt)

def draw_driver(frame, steer, look, tilt):
    """Draw legs, wheel and arms onto an RGB picture. steer: -1 (left) to 1 (right)."""
    spin = -TURN * max(-1.0, min(1.0, steer))
    for side in (-1, 1):
        leg = [[0.08, side * 0.11, 0.66], [0.32, side * 0.15, 0.60], [0.56, side * 0.17, 0.62]]
        tube(frame, *bend(leg, [0.085, 0.065], 9), PANTS, look, tilt)
    if DRAW_WHEEL:
        draw_wheel(frame, spin, look, tilt)
    for side in (-1, 1):
        draw_arm(frame, side, spin, look, tilt)
    return frame
