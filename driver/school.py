"""Lane school: the network steers, gets put back in the middle of the lane, trains, and goes again.

It only learns WHERE the lane is. Stopping, following cars and speed come from my own driving.

python -m driver.school                 2 laps of drive + train
python -m driver.school --hours 2       keeps going for 2 hours
python -m driver.school --town Town03   drives in Town03 instead of TOWN below
"""
import csv
import math
import os
import random
import shutil
import subprocess
import sys
import time
import carla
import cv2
import numpy as np
from driver.expert import AHEAD, how_lost, lane_points, lane_speed
from driver.pilot import Pilot, aim, follow_path, pedals
from paths import MODELS, SCHOOL
sys.path.append(r"C:\CARLA\PythonAPI\carla")
from agents.navigation.global_route_planner import GlobalRoutePlanner

CARLA_EXE = r"C:\CARLA\CarlaUE4.exe"
STEP = 0.05            # seconds of driving per frame
PICTURES = 6000        # how many to save each lap (10 minutes of driving)
TOWN = "Town10HD"      # Town01 to Town05 or Town10HD. Never use your test town here
if "--town" in sys.argv:
    TOWN = sys.argv[sys.argv.index("--town") + 1]
COLUMNS = ["frame", "speed", "command"] + [f"p{i}" for i in range(16)]

def connect():
    """Connect to CARLA, and start it if it isn't running."""
    client = carla.Client("localhost", 2000)
    client.set_timeout(20.0)
    try:
        client.get_server_version()
    except RuntimeError:
        print("starting CARLA...")
        subprocess.Popen([CARLA_EXE, "-windowed", "-ResX=320", "-ResY=180"])
        time.sleep(45)
    client.set_timeout(60.0)
    return client

def hidden_lane_change(route):
    """True if the route slides sideways into another lane without saying so.
    Each step of a route is about 2 meters forward. A real lane change moves about 3.5 meters sideways,
    so anything over 1.5 meters sideways in one step is a hidden lane change."""
    for (a, _), (b, _) in zip(route, route[1:]):
        ahead = a.transform.get_forward_vector()
        dx = b.transform.location.x - a.transform.location.x
        dy = b.transform.location.y - a.transform.location.y
        if abs(ahead.x * dy - ahead.y * dx) > 1.5:
            return True
    return False

class School:
    def __init__(self, client):
        self.client = client
        self.world = client.get_world()
        self.lock_step(False)
        if TOWN not in self.world.get_map().name:
            print(f"loading {TOWN}, this can take up to a minute...")
            self.world = client.load_world(TOWN)
            time.sleep(2)
        for old in self.world.get_actors().filter("vehicle.*"):
            old.destroy()
        time.sleep(1)
        library = self.world.get_blueprint_library()
        self.map = self.world.get_map()
        self.spots = self.map.get_spawn_points()
        self.planner = GlobalRoutePlanner(self.map, 2.0)
        # Lights don't matter in lane school, so hold them all green
        for light in self.world.get_actors().filter("traffic.traffic_light*"):
            light.set_state(carla.TrafficLightState.Green)
        self.world.freeze_all_traffic_lights(True)
        tesla = library.find("vehicle.tesla.model3")
        tesla.set_attribute("role_name", "hero")
        spot = random.choice(self.spots)
        self.car = self.world.spawn_actor(tesla, spot)
        kind = library.find("sensor.camera.rgb")
        kind.set_attribute("image_size_x", "400")
        kind.set_attribute("image_size_y", "240")
        self.pictures = {}
        self.eye = self.world.spawn_actor(kind, carla.Transform(carla.Location(x=1.5, z=1.6)), attach_to=self.car)
        self.eye.listen(lambda image: self.pictures.__setitem__(image.frame, image))
        self.crashed = []
        self.bumper = self.world.spawn_actor(library.find("sensor.other.collision"), carla.Transform(), attach_to=self.car)
        self.bumper.listen(lambda event: self.crashed.append(event.other_actor.type_id))
        self.lock_step(True)

    def lock_step(self, on):
        settings = self.world.get_settings()
        settings.synchronous_mode = on
        settings.fixed_delta_seconds = STEP if on else None
        self.world.apply_settings(settings)

    def close(self):
        try:
            self.lock_step(False)
            self.world.freeze_all_traffic_lights(False)
            self.world.reset_all_traffic_lights()
            for sensor in (self.eye, self.bumper):
                sensor.stop()
                sensor.destroy()
            self.car.destroy()
        except RuntimeError as problem:
            print("cleanup:", problem)

    def tick(self):
        """Move the world one frame and return the matching picture (RGB)."""
        frame = self.world.tick()
        began = time.time()
        while frame not in self.pictures:
            if time.time() - began > 10:
                raise RuntimeError("the camera stopped sending pictures")
            time.sleep(0.001)
        image = self.pictures[frame]
        self.pictures = {k: v for k, v in self.pictures.items() if k > frame}
        raw = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
        return raw[:, :, 2::-1].copy()

    def new_trip(self):
        """Put the car somewhere empty with a new route."""
        for _ in range(200):
            spot = random.choice(self.spots)
            route = self.planner.trace_route(spot.location, random.choice(self.spots).location)
            if len(route) > 60 and not any(p[1].value in (5, 6) for p in route) and not hidden_lane_change(route):
                break
        self.car.set_target_velocity(carla.Vector3D(0, 0, 0))
        self.car.apply_control(carla.VehicleControl(brake=1.0))
        self.car.set_transform(spot)
        for _ in range(10):
            self.tick()
        self.crashed.clear()
        points = np.array([[p[0].transform.location.x, p[0].transform.location.y] for p in route])
        return points, [p[1].value for p in route]

    def lap(self, pilot, writer, session):
        """Drive until enough pictures are saved. pilot=None means the lane teacher steers the whole lap."""
        os.makedirs(os.path.join(SCHOOL, session), exist_ok=True)
        stats = {"meters": 0.0, "drifted": 0, "crashed": 0, "trips": 0}
        saved = count = 0
        route, options = self.new_trip()
        step = waiting = helping = 0
        weave = steer = 0.0
        pace = random.uniform(0.5, 1.0)
        picture = self.tick()
        shown = time.time()

        while saved < PICTURES:
            here = self.car.get_transform()
            v = self.car.get_velocity()
            speed = math.hypot(v.x, v.y)
            window = route[step:step + 15]
            step += int(np.hypot(window[:, 0] - here.location.x, window[:, 1] - here.location.y).argmin())
            path = route[step:step + 45]
            lost, turned = how_lost(path, here) if len(path) > 2 else (0, 0)

            if self.crashed or step > len(route) - 18 or lost > 6 or waiting > 20 / STEP:
                if self.crashed:
                    stats["crashed"] += 1
                elif lost <= 6 and waiting <= 20 / STEP:
                    stats["trips"] += 1
                route, options = self.new_trip()
                step = waiting = helping = 0
                weave = steer = 0.0
                pace = random.uniform(0.5, 1.0)
                if pilot:
                    pilot.steer = 0.0
                picture = self.tick()
                continue
            waiting = waiting + 1 if speed < 0.3 else 0

            turns = [o for o in options[step:step + 12] if o in (1, 2, 3)]
            command = turns[0] if turns else 0
            target = float(lane_speed(path, pace))
            reach = max(5.0, speed)
            right_steer = aim(lane_points(path, here, speed, [reach])[0])

            if pilot:
                old = pilot.steer
                _, _, plan = pilot.drive(picture, speed, command, 0.4)
                steering = follow_path(plan, speed)[0] is not None
                if not steering:           # it wants to stop, so there's no steering to test
                    pilot.steer = old + (right_steer - old) * 0.4
                if lost > 1.4 or turned > 40 and lost > 0.7:
                    if helping == 0:
                        stats["drifted"] += 1
                    helping = int(2 / STEP)
                elif helping > 1 or helping == 1 and lost < 0.5:
                    helping -= 1
            teaching = pilot is None or helping > 0

            if teaching:
                steer += (right_steer - steer) * 0.5
                if pilot:
                    pilot.steer = steer
                else:                  # weave on purpose, so it sees how to recover
                    if random.random() < STEP / 3:
                        weave = random.uniform(-0.16, 0.16)
                    weave *= 0.94
            else:
                steer = pilot.steer
                if steering:               # no credit when it wasn't really steering
                    stats["meters"] += speed * STEP
            gas, brake = pedals(target, speed)
            self.car.apply_control(carla.VehicleControl(throttle=gas, steer=float(np.clip(steer + weave, -1, 1)), brake=brake))

            # Save the picture with where the lane really goes, no matter who was steering
            count += 1
            if count % 2 == 0 and speed > 0.5:
                name = f"{session}/{count}"
                cv2.imwrite(f"{SCHOOL}/{name}_front.jpg", cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
                lane = lane_points(path, here, speed, AHEAD)
                writer.writerow([name, round(speed, 3), command] + [round(float(p), 3) for p in lane.ravel()])
                saved += 1
            if time.time() - shown > 30:
                shown = time.time()
                print(f"    {saved}/{PICTURES} pictures")
            picture = self.tick()
        return stats

def run_lap(network, session):
    """One lap of driving. Reconnects and tries again if CARLA has a problem."""
    os.makedirs(SCHOOL, exist_ok=True)
    for attempt in range(4):
        school = None
        try:
            school = School(connect())
            new = not os.path.exists(SCHOOL / "data.csv")
            with open(SCHOOL / "data.csv", "a", newline="") as f:
                writer = csv.writer(f)
                if new:
                    writer.writerow(COLUMNS)
                return school.lap(Pilot() if network else None, writer, f"{session}_{attempt}")
        except RuntimeError as problem:
            print("problem with CARLA:", problem, "- trying again")
            time.sleep(15)
        finally:
            if school:
                school.close()
    raise SystemExit("CARLA kept failing, so I stopped. Everything saved so far is fine.")

def main():
    from driver.train import train
    hours = float(sys.argv[sys.argv.index("--hours") + 1]) if "--hours" in sys.argv else 0
    began = time.time()
    os.makedirs(SCHOOL, exist_ok=True)
    lap = len([f for f in os.listdir(SCHOOL) if os.path.isdir(os.path.join(SCHOOL, f))])
    best = -1.0
    if os.path.exists(SCHOOL / "best.txt"):
        best = float(open(SCHOOL / "best.txt").read())

    if not os.path.exists(MODELS / "brain.pt"):
        print("Lap 0: the lane teacher steers and weaves on purpose")
        run_lap(False, time.strftime("%m%d_%H%M%S"))
        train(fresh=True)

    laps = 0
    while laps < 2 or (hours and time.time() - began < hours * 3600):
        laps += 1
        lap += 1
        print(f"\nLap {laps}: the network steers in {TOWN}")
        shutil.copy(MODELS / "brain.pt", SCHOOL / "tested.pt")
        stats = run_lap(True, time.strftime("%m%d_%H%M%S"))
        wrong = stats["drifted"] + stats["crashed"]
        score = stats["meters"] / max(wrong, 1)
        print(f"  steered {stats['meters'] / 1609:.2f} miles by itself, finished {stats['trips']} trips")
        print(f"  drifted out of the lane {stats['drifted']} times, crashed {stats['crashed']} times")
        print(f"  SCORE: {score:.0f} meters per mistake")
        new = not os.path.exists(SCHOOL / "scores.csv")
        with open(SCHOOL / "scores.csv", "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["when", "score"] + list(stats))
            writer.writerow([time.strftime("%m-%d %H:%M"), round(score, 1)] + [round(v, 1) for v in stats.values()])
        if score > best:
            best = score
            shutil.copy(SCHOOL / "tested.pt", MODELS / "brain_best.pt")
            open(SCHOOL / "best.txt", "w").write(str(best))
            print("  best one yet, saved as models/brain_best.pt")
        train()
    print("\nDone. Best score:", round(best), "meters per mistake. Now run python -m car.cockpit, turn on FSD and correct it.")

if __name__ == "__main__":
    main()