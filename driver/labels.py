"""Navigation command, lead-car gap and red-light gap from jaywalk streams.

The camera network only ever sees cameras, speed and the route, so the command is read from the route.
Recording and correction may use the simulator's objects and lights for the detection labels, the same
way the CARLA coach recorder did.
"""
import math
import numpy as np
from driver.expert import along_route

FAR = 999.0
LOOK = 28.0          # m of route used to decide left / right / straight
TURN = 0.40          # rad of heading change that counts as a turn (~23 degrees)


def command_of(route):
    """0 follow the road, 1 turn left, 2 turn right, 3 go straight through a bend that stays small.

    Route points are (metres ahead, metres right). A positive heading change is a right turn.
    """
    if route is None or len(route) < 6:
        return 0
    path, far = along_route(route)
    near = min(4.0, far[-1] * 0.2)
    look = min(LOOK, far[-1])
    if look < 8:
        return 0

    def heading(at):
        i = int(np.searchsorted(far, at))
        i = min(max(i, 1), len(path) - 1)
        step = path[i] - path[i - 1]
        return math.atan2(step[1], step[0])

    turn = (heading(look) - heading(near) + math.pi) % (2 * math.pi) - math.pi
    if turn <= -TURN:
        return 1
    if turn >= TURN:
        return 2
    # a clear kink that is still too small to call a turn: tell the network to go straight
    mid = heading(min(12.0, look)) - heading(near)
    mid = (mid + math.pi) % (2 * math.pi) - math.pi
    return 3 if abs(mid) > 0.18 else 0


def car_gap(route, objects, nose=2.3):
    """Metres from the front bumper to the closest vehicle or person on the route, else 999."""
    if not objects or route is None or len(route) < 2:
        return FAR
    path, far = along_route(route)
    best = FAR
    for o in objects:
        if o.get("kind") not in ("vehicle", "person", "cyclist", "parked"):
            continue
        x, y = float(o["x"]), float(o["y"])
        if x < 0:
            continue
        away = np.hypot(path[:, 0] - x, path[:, 1] - y)
        i = int(away.argmin())
        half_w = float(o.get("width", 2.0)) / 2
        half_l = float(o.get("length", 4.5)) / 2
        if away[i] > 1.0 + half_w:
            continue
        gap = far[i] - nose - half_l
        if gap < best:
            best = gap
    return float(best)


def light_gap(light):
    """Metres to a red or yellow light on the route, else 999. Yellow is treated like red, as in CARLA."""
    if not light:
        return FAR
    if light.get("colour") in ("red", "yellow"):
        return float(max(light.get("distance", FAR), 0.0))
    return FAR


def teacher_plan(speed, want, times=(0.5, 1.0, 1.5, 2.0), accel=2.5, hz=20):
    """How far Rules would travel in the next 0.5-2 s if it chased `want` m/s from the current speed."""
    v, dist, out, step = float(speed), 0.0, [], 1.0 / hz
    marks = [int(round(t * hz)) for t in times]
    for i in range(1, marks[-1] + 1):
        dv = max(-accel * step, min(accel * step, want - v))
        v = max(0.0, v + dv)
        dist += v * step
        if i in marks:
            out.append(dist)
    return out
