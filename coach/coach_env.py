"""RL coach environment: a headless CARLA world with top-down observations, reward and termination.
Not run directly; used by coach.coach_train (via worker) and coach.coach_watch.
"""
import math
import random
import subprocess
import sys
import time
from collections import deque
import carla
import numpy as np
from coach.coach_view import TownView, box_corners
from car.traffic import find_lead, red_light_gap, safe_speed, stop_waypoints
sys.path.append(r"C:\CARLA\PythonAPI\carla")
from agents.navigation.global_route_planner import GlobalRoutePlanner

CARLA_EXE = r"C:\CARLA\CarlaUE4.exe"
STEP = 0.1            # s per env step
MAX_SPEED = 11.2      # m/s (~25 mph)
TURN_G = 3.0          # m/s^2 sideways; ~10-15 mph through town corners
TRAFFIC = 20
LONGEST = 3000        # 5 min episode cap
RED = (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow)
STATES = {carla.TrafficLightState.Red: 0, carla.TrafficLightState.Yellow: 1, carla.TrafficLightState.Green: 2}
CRASH, RAN_RED, OFF_ROUTE, BLOCKED = -10.0, -10.0, -10.0, -5.0


def start_server(port):
    """Launch a headless CARLA on this port unless one is already running."""
    client = carla.Client("localhost", port)
    client.set_timeout(5.0)
    try:
        client.get_server_version()
        return
    except RuntimeError:
        pass
    print(f"starting CARLA on port {port} (no graphics card use at all)...")
    # -nullrhi disables rendering entirely, so a server uses almost no VRAM. The coach draws its own
    # view and never needs camera images, which is what lets 4 servers fit on one GPU.
    subprocess.Popen([CARLA_EXE, f"-carla-rpc-port={port}", "-nullrhi", "-nosound"])
    time.sleep(60)


def hidden_lane_change(route):
    """True if the route shifts >1.5 m sideways in one ~2 m step (an unannounced lane change). Same as car.cockpit."""
    for (a, _), (b, _) in zip(route, route[1:]):
        ahead = a.transform.get_forward_vector()
        dx = b.transform.location.x - a.transform.location.x
        dy = b.transform.location.y - a.transform.location.y
        if abs(ahead.x * dy - ahead.y * dx) > 1.5:
            return True
    return False


def turn_speeds(route):
    """Comfortable speed at every route point, from how fast the lane heading changes over ~8 m."""
    yaw = np.unwrap(np.radians([p[0].transform.rotation.yaw for p in route]))
    spots = np.array([[p[0].transform.location.x, p[0].transform.location.y] for p in route])
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(spots, axis=0).T))])
    n = np.arange(len(route))
    a, b = np.maximum(n - 2, 0), np.minimum(n + 2, len(route) - 1)
    bend = np.abs(yaw[b] - yaw[a]) / np.maximum(along[b] - along[a], 1.0)
    return np.sqrt(TURN_G / np.maximum(bend, 1e-3))


class CoachEnv:
    def __init__(self, port, tm_port, town, seed):
        start_server(port)
        self.client = carla.Client("localhost", port)
        self.client.set_timeout(60.0)
        self.world = self.client.get_world()
        self.settings(sync=False)
        if town not in self.world.get_map().name:
            self.world = self.client.load_world(town)
            time.sleep(2)
        self.settings(sync=False)
        for old in self.world.get_actors().filter("vehicle.*"):
            old.destroy()
        self.random = random.Random(seed)
        self.town = town
        self.map = self.world.get_map()
        self.spots = self.map.get_spawn_points()
        self.planner = GlobalRoutePlanner(self.map, 2.0)
        self.view = TownView(self.map)

        # stop lines: (light, center for distance checks, corners for drawing)
        self.stops = []
        for light in self.world.get_actors().filter("traffic.traffic_light*"):
            for w in stop_waypoints(light):
                loc, r = w.transform.location, w.transform.get_right_vector()
                f = w.transform.get_forward_vector()
                half = w.lane_width / 2
                corners = np.array([[loc.x + r.x * s + f.x * a, loc.y + r.y * s + f.y * a]
                                    for s, a in ((-half, 0), (half, 0), (half, 0.6), (-half, 0.6))])
                self.stops.append((light, np.array([loc.x, loc.y]), corners))

        library = self.world.get_blueprint_library()
        tesla = library.find("vehicle.tesla.model3")
        tesla.set_attribute("role_name", "hero")
        self.car = self.world.spawn_actor(tesla, self.spots[0])
        self.crashed = []
        self.bumper = self.world.spawn_actor(library.find("sensor.other.collision"), carla.Transform(), attach_to=self.car)
        self.bumper.listen(lambda event: self.crashed.append(event.other_actor.type_id))

        self.manager = self.client.get_trafficmanager(tm_port)
        self.manager.set_global_distance_to_leading_vehicle(2.5)
        self.manager.set_random_device_seed(seed)
        kinds = [k for k in library.filter("vehicle.*")
                 if k.has_attribute("base_type") and k.get_attribute("base_type") == "car"]
        spots = list(self.spots[1:])
        self.random.shuffle(spots)
        self.others = []
        for spot in spots[:TRAFFIC]:
            other = self.world.try_spawn_actor(self.random.choice(kinds), spot)
            if other:
                other.set_autopilot(True, tm_port)
                self.others.append(other)
        self.settings(sync=True)
        self.manager.set_synchronous_mode(True)
        for _ in range(10):
            self.world.tick()

    def settings(self, sync):
        s = self.world.get_settings()
        s.synchronous_mode = sync
        s.fixed_delta_seconds = STEP if sync else None
        s.no_rendering_mode = sync         # restored on close so the server is usable afterwards
        self.world.apply_settings(s)

    def close(self):
        try:
            self.manager.set_synchronous_mode(False)
            self.settings(sync=False)
            self.bumper.stop()
            self.client.apply_batch([carla.command.DestroyActor(a) for a in self.others + [self.bumper, self.car]])
        except RuntimeError:
            pass

    # ---------- a new episode ----------
    def new_route(self, start):
        for _ in range(100):
            goal = self.random.choice(self.spots).location
            route = self.planner.trace_route(start, goal)
            if (len(route) > 150 and not any(p[1].value in (5, 6) for p in route)
                    and not hidden_lane_change(route) and route[0][0].transform.location.distance(start) < 2):
                return route
        return None

    def check_alive(self):
        """CARLA occasionally destroys actors on its own. Drop vanished traffic cars (and log it) instead of
        crashing on them; raise if the ego car vanished so the worker restarts."""
        alive = {a.id for a in self.world.get_actors([self.car.id] + [a.id for a in self.others])}
        if self.car.id not in alive:
            raise RuntimeError("our own car was removed by CARLA")
        gone = [a for a in self.others if a.id not in alive]
        if gone:
            print(f"[{self.town}] CARLA removed {len(gone)} traffic car(s), carrying on without them")
            self.others = [a for a in self.others if a.id in alive]

    def reset(self):
        self.check_alive()
        for _ in range(50):
            spot = self.random.choice(self.spots)
            clear = all(a.get_location().distance(spot.location) > 10 for a in self.others)
            route = self.new_route(spot.location) if clear else None
            if route:
                break
            self.world.tick()
        if route is None:       # fall back to any route so training never stalls
            route = self.planner.trace_route(spot.location, self.random.choice(self.spots).location)
        self.car.set_target_velocity(carla.Vector3D(0, 0, 0))
        self.car.apply_control(carla.VehicleControl(brake=1.0))
        self.car.set_transform(spot)
        for _ in range(5):
            self.world.tick()
        self.crashed.clear()
        self.route = route
        self.points = np.array([[p[0].transform.location.x, p[0].transform.location.y] for p in route])
        self.turns = turn_speeds(route)
        self.step_on_route = 0
        self.steps = self.still = 0
        self.last = (0.0, 0.0, 0.0)            # steer, gas, brake
        self.history = deque(maxlen=11)        # traffic boxes over the last 1 s
        self.last_stop, self.last_gap, self.last_red = None, 999, False
        self.meters = 0.0
        return self.observe()[0]

    # ---------- what the coach sees ----------
    def observe(self):
        self.check_alive()
        here = self.car.get_transform()
        cars = [(a.get_transform(), a.bounding_box.extent, a.get_velocity().length()) for a in self.others]
        self.history.append([box_corners(t, e) for t, e, _ in cars])
        lights = []
        for light, spot, corners in self.stops:
            if abs(spot[0] - here.location.x) < 40 and abs(spot[1] - here.location.y) < 40:
                lights.append((corners, STATES.get(light.get_state(), 2)))
        past = list(self.history)
        layers = [past[-1], past[max(0, len(past) - 6)], past[0]]
        view = self.view.draw(here, self.points[self.step_on_route:self.step_on_route + 60], layers, lights)
        v = self.car.get_velocity()
        yaw = math.radians(here.rotation.yaw)
        sideways = -v.x * math.sin(yaw) + v.y * math.cos(yaw)
        speed = math.hypot(v.x, v.y)
        numbers = np.array([speed / 10, sideways / 2, *self.last], np.float32)
        return (view, numbers), here, cars, speed

    # ---------- one step ----------
    def step(self, action):
        steer, push = float(action[0]), float(action[1])
        gas, brake = (push, 0.0) if push > 0 else (0.0, -push)
        wiggle = abs(steer - self.last[0])
        self.car.apply_control(carla.VehicleControl(throttle=gas, steer=steer, brake=brake))
        self.last = (steer, gas, brake)
        self.world.tick()
        self.steps += 1
        obs, here, cars, speed = self.observe()
        self.meters += speed * STEP

        # route progress, lateral offset, heading error
        window = self.points[self.step_on_route:self.step_on_route + 15]
        away = np.hypot(window[:, 0] - here.location.x, window[:, 1] - here.location.y)
        self.step_on_route += int(away.argmin())
        wp = self.route[self.step_on_route][0].transform
        f = wp.get_forward_vector()
        dx, dy = here.location.x - wp.location.x, here.location.y - wp.location.y
        off = abs(f.x * dy - f.y * dx)
        heading = abs((here.rotation.yaw - wp.rotation.yaw + 180) % 360 - 180)

        # Target speed drops so the car can brake smoothly to 5 m behind a lead car or 1 m before a red
        # line; this is what makes stopping score well instead of being punished as "too slow".
        path = self.points[self.step_on_route:self.step_on_route + 100]
        right_speed = MAX_SPEED
        if len(path) > 2:
            hops = np.hypot(*np.diff(path[:20], axis=0).T)
            ahead = np.concatenate([[0], np.cumsum(hops)])
            corners = self.turns[self.step_on_route:self.step_on_route + 20]
            right_speed = min(right_speed, float(np.sqrt(corners ** 2 + 2 * 2.5 * ahead).min()))
            lead, gap = find_lead(path, here, cars)
            if lead is not None:
                right_speed = min(right_speed, safe_speed(gap, cars[lead][2], 5))
            light = red_light_gap(path, [(l, s) for l, s, _ in self.stops], RED, here)
            if light < 999:
                right_speed = min(right_speed, safe_speed(light, 0, 0.5))

        self.off, self.right_speed = off, right_speed        # coach_correct decides when to step in from these
        reward = 1.0 - abs(speed - right_speed) / MAX_SPEED
        reward -= 0.5 * off
        reward -= math.radians(min(heading, 90))    # Roach-style heading penalty: ~-0.17/step at 10 deg off
        reward -= wiggle            # scales with the change, so smaller corrections always score better

        # red-light run: same rule as the exam, so the coach is graded the same way
        stop, gap = self.stop_ahead(path, here)
        red_now = stop is not None and self.stops[stop][0].get_state() == carla.TrafficLightState.Red
        ran_red = (self.last_stop is not None and stop != self.last_stop and self.last_gap < 3
                   and self.last_red and speed > 1.0)
        self.last_stop, self.last_gap, self.last_red = stop, gap, red_now

        self.still = self.still + 1 if speed < 0.1 and right_speed > 1 else 0
        end = None
        if self.crashed:
            end, reward = "crashed", reward + CRASH
        elif ran_red:
            end, reward = "ran a red", reward + RAN_RED
        elif off > 2.5:
            end, reward = "off route", reward + OFF_ROUTE
        elif self.still * STEP > 60:
            end, reward = "blocked", reward + BLOCKED
        elif self.step_on_route >= len(self.route) - 5:
            # goal reached: chain a new route so the episode continues
            route = self.new_route(here.location)
            if route:
                self.route = route
                self.points = np.array([[p[0].transform.location.x, p[0].transform.location.y] for p in route])
                self.turns = turn_speeds(route)
                self.step_on_route = 0
            else:
                end = "arrived"
        if end is None and self.steps >= LONGEST:
            end = "time up"
        info = {"end": end, "meters": self.meters, "steps": self.steps} if end else {}
        if end in ("arrived", "time up"):
            info["final"] = obs     # not a mistake: the trainer adds the value of what would have come next
        return obs, reward, end is not None, info

    def stop_ahead(self, path, here):
        """Next stop line on the route, any light color: (index, meters to it) or (None, 999)."""
        path = path[:25]
        if len(path) < 2:
            return None, 999
        hop = path[1] - path[0]
        start = float((np.array([here.location.x, here.location.y]) - path[0]) @ hop / max(np.hypot(*hop), 0.01))
        along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))]) - start
        best, best_gap = None, 999
        for n, (_, spot, _) in enumerate(self.stops):
            away = np.hypot(path[:, 0] - spot[0], path[:, 1] - spot[1])
            i = int(away.argmin())
            gap = along[i] - 2.4
            if away[i] < 1.8 and -1 < gap < best_gap:
                best, best_gap = n, gap
        return best, best_gap


def worker(conn, port, tm_port, town, seed):
    """Worker process: owns one CARLA server and CoachEnv, serves step/close over the pipe, restarts CARLA on crashes."""
    env = None
    while True:
        try:
            if env is None:
                env = CoachEnv(port, tm_port, town, seed)
                conn.send(("ready", env.reset()))
            cmd, data = conn.recv()
            if cmd == "close":
                env.close()
                conn.close()
                return
            obs, reward, done, info = env.step(data)
            if done:
                obs = env.reset()
            conn.send(("step", (obs, reward, done, info)))
        except (EOFError, BrokenPipeError, KeyboardInterrupt):
            # trainer exited or Ctrl+C: restore server settings before quitting
            if env is not None:
                env.close()
            return
        except RuntimeError as problem:
            print(f"[{town} on {port}] CARLA problem: {problem}. Restarting it...")
            env = None
            time.sleep(10)
            start_server(port)