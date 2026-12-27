"""Shared jaywalk helpers: open a world, pick a drive, save camera pictures the trainer can read."""
import math
import random
from types import SimpleNamespace
import cv2
import numpy as np
from car.cameras import CAMERAS, NAMES
from driver.expert import AHEAD, lane_points, route_left
from driver.labels import car_gap, command_of, light_gap
from paths import use_jaywalk

HZ = 20
EVERY = 4                 # save every 4th tick: 5 Hz, same as the CARLA coach recorder
HOLD = 100                # ticks a frame waits (5 s), so the lead-up to a crash can be dropped
FUTURE = [10, 20, 30, 40] # ticks ahead for d0-d3 at 20 Hz
VEHICLE = "sedan"
MIN_FREE = 50e9

# Exam streets and scenes stay out of recording, so the exam is not a replay of training roads.
HOLD_OUT = {
    "nyc": {"Perry Street", "Broadway", "8th Avenue", "7th Avenue", "West 12th Street", "6th Avenue", "Bleecker Street"},
    "sf": {"Castro Street", "Steiner Street", "Filbert Street", "Geary Boulevard", "Haight Street",
           "Valencia Street", "Columbus Avenue"},
}


def open_world(scene, images=True, watch=False):
    use_jaywalk()
    from jaywalk import World
    return World(scene, cameras=CAMERAS, images=images, hz=HZ, watch=watch)


def make_scene(**options):
    use_jaywalk()
    from jaywalk.scene import Scene
    options.setdefault("vehicle", VEHICLE)
    return Scene(**options)


def streets(city_name, held_out=True):
    """Start streets long enough for a town drive. Exam streets can be left out."""
    use_jaywalk()
    from jaywalk.city import city
    skip = HOLD_OUT.get(city_name, set()) if held_out else set()
    out = []
    for name, spots in city(city_name).streets().items():
        if name in skip:
            continue
        if max(s["metres"] for s in spots) >= 180:
            out.append(name)
    return out


def random_drive(picker, city_name=None):
    """A varied NYC or SF drive: street, length, turns, traffic, hour and seed."""
    city_name = city_name or picker.choice(["nyc", "sf"])
    names = streets(city_name)
    turns_choices = [[], ["straight"], ["left"], ["right"], ["straight", "left"], ["straight", "right"],
                     ["left", "straight"], ["right", "straight"]]
    last = None
    for _ in range(40):
        start = picker.choice(names)
        turns = picker.choice(turns_choices)
        metres = picker.choice([220, 280, 340, 400, 480])
        try:
            scene = make_scene(
                name=f"{city_name}_{start.replace(' ', '_')}",
                city=city_name, start=start, metres=metres, turns=turns,
                seed=picker.randrange(1, 10_000),
                cars=picker.choice([12, 20, 30, 45, 70]),
                people=picker.choice([20, 40, 70, 110]),
                hour=picker.choice([None, None, 8.5, 15.5, 21.0]),
                speed=picker.choice([0, 0, 4, 6]),
            )
            scene.place()
            return scene
        except Exception as problem:
            last = problem
    raise RuntimeError(f"could not pick a drive in {city_name}: {last}")


def pictures_of(state):
    """RGB copies, because jaywalk marks the live buffers read-only."""
    return {name: np.array(state.images[name], copy=True) for name in NAMES}


def save_pictures(folder, name, pictures):
    """Write RGB pictures as JPEGs. OpenCV expects BGR."""
    for camera, picture in pictures.items():
        cv2.imwrite(str(folder / f"{name}_{camera}.jpg"), picture[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])


def row_of(state, city_name):
    """One training row without the future distances: town, speed, command, gaps, pose, route left."""
    command = command_of(state.route)
    pose = state.pose
    left = max(route_left(state.route), state.route_length - state.progress)
    return [city_name, round(float(state.speed), 3), int(command),
            round(car_gap(state.route, state.objects), 3), round(light_gap(state.light), 3),
            round(float(pose["x"]), 3), round(float(pose["z"]), 3), round(math.degrees(pose["yaw"]), 3),
            round(float(left), 3)]


def lane_of(state):
    return [round(float(p), 3) for p in lane_points(state.route, AHEAD).ravel()]


def rules_view(state):
    """What Rules.act reads. Used by the recorder and by correction labels."""
    return SimpleNamespace(speed=state.speed, route=state.route, speed_limit=state.speed_limit,
                           light=state.light, objects=state.objects)


def want_speed(teacher, state):
    """Ask Rules, then read the speed its planner was chasing. Rules.act stores nothing, so recompute the cap."""
    s = rules_view(state)
    room, top = 1e9, s.speed_limit
    for i in range(2, len(s.route) - 6, 3):
        (ax, ay), (bx, by), (cx, cy) = s.route[i - 2], s.route[i + 2], s.route[min(len(s.route) - 1, i + 6)]
        bend = math.atan2(cy - by, cx - bx) - math.atan2(by - ay, bx - ax)
        bend = abs((bend + math.pi) % (2 * math.pi) - math.pi) / 4
        if bend > .01:
            corner = math.sqrt(2.2 / bend)
            top = min(top, math.sqrt(corner ** 2 + 2 * 1.8 * i))
    teacher.stopping = bool(s.light) and (s.light["colour"] == "red" or s.light["colour"] == "yellow"
                                          and (teacher.stopping or s.light["distance"] > s.speed ** 2 / 7))
    if teacher.stopping and s.light["distance"] > -1.5:
        room = min(room, s.light["distance"] - .5)
    nose, half = teacher.vehicle["length"] / 2, teacher.vehicle["width"] / 2
    for o in s.objects:
        if o["x"] < 0 or o["x"] > 60 or abs(o["y"]) > 25:
            continue
        walks = o["kind"] in ("person", "cyclist")
        away, moving = o["speed"] * math.cos(o["yaw"]), o["speed"] * math.sin(o["yaw"])
        when = min(3.5, max(0, o["x"] - nose) / max(2, s.speed))
        size = abs(math.sin(o["yaw"])) * o["length"] / 2 + abs(math.cos(o["yaw"])) * o["width"] / 2
        along = abs(math.cos(o["yaw"])) * o["length"] / 2 + abs(math.sin(o["yaw"])) * o["width"] / 2
        for t in (0, when / 2, when, when + 1.2) if walks else (0, when / 2, when):
            x, y = o["x"] + (0 if away > 0 else away * t), o["y"] + moving * t
            near = min(range(len(s.route)), key=lambda i: (s.route[i][0] - x) ** 2 + (s.route[i][1] - y) ** 2, default=None)
            if near is None:
                continue
            gap = math.hypot(s.route[near][0] - x, s.route[near][1] - y)
            if gap < half + size + ((1 if o["speed"] > .1 else .4) if walks else .25):
                free = near + 1 - nose - along - (3 if walks else 2)
                room = min(room, free + max(0, away) ** 2 / 7)
    if room < 1e8:
        top = min(top, math.sqrt(2 * 2.6 * max(0, room)))
    return float(top)
