"""Records the coach driving with 4 cameras, as training data for the camera network. Runs unattended.

python -m coach.coach_record --hours 0.2      short check
python -m coach.coach_record --hours 8        overnight
Starts its own rendering CARLA on port 2000 if none is open. Ctrl+C is safe; saved data is kept.

Writes data/coach/<town>_<time>/ and data/coach/data.csv. Labels: p0-p15 is the lane ahead (where to
drive), d0-d3 is how far the coach travels in the next 0.5-2 s (how fast). Taking the position from the
lane instead of the coach's own path keeps its small swerves out of the data.
"""
import csv
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import carla
import cv2
import numpy as np
import torch
from car.traffic import find_lead, red_light_gap
from coach.coach_env import CARLA_EXE, RED, STEP, CoachEnv
from coach.coach_model import Coach, to_controls
from driver.expert import AHEAD, lane_points
from paths import DATA, MODELS

TOWNS = ["Town10HD", "Town03", "Town01", "Town02"]    # Town05 held out for the exam
FOLDER = DATA / "coach"
PORT, TM_PORT = 2000, 8000
CHUNK = 20 * 60       # simulated s per town before switching
EVERY = 2             # save every 2nd step (5 Hz)
HOLD = 50             # steps a frame waits before it's written, so the lead-up to a mistake can be dropped
FUTURE = [5, 10, 15, 20]     # steps ahead for d0-d3
MIN_FREE = 50e9       # stop when the disk gets this full (bytes)

# Same mounts as car.cockpit. Together they cover 360 degrees.
CAMERAS = {
    "front": (carla.Location(x=1.5, z=1.6), 0, 0, 90),
    "left": (carla.Location(x=0.4, y=-1.1, z=1.3), -80, -5, 100),
    "right": (carla.Location(x=0.4, y=1.1, z=1.3), 80, -5, 100),
    "back": (carla.Location(x=-2.2, z=1.4), 180, -5, 100),
}
COLUMNS = (["frame", "town", "speed", "command", "car_gap", "light_gap", "x", "y", "yaw", "route_left"]
           + [f"d{i}" for i in range(4)] + [f"p{i}" for i in range(16)])


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def start_carla():
    client = carla.Client("localhost", PORT)
    client.set_timeout(5.0)
    try:
        client.get_server_version()
        return
    except RuntimeError:
        pass
    print("starting CARLA...")
    subprocess.Popen([CARLA_EXE, f"-carla-rpc-port={PORT}", "-windowed", "-ResX=320", "-ResY=180", "-nosound"])
    time.sleep(45)


class NoPictures(RuntimeError):
    pass


class LastFrame:
    """World proxy that remembers the id of the last tick, to match camera images to it."""
    def __init__(self, world):
        self.world = world
        self.frame = 0

    def tick(self):
        self.frame = self.world.tick()
        return self.frame

    def __getattr__(self, name):
        return getattr(self.world, name)


class RecordEnv(CoachEnv):
    """CoachEnv with rendering on and the 4 cameras attached."""
    def __init__(self, town, seed):
        super().__init__(PORT, TM_PORT, town, seed)
        self.world = LastFrame(self.world)
        self.images = {name: {} for name in CAMERAS}
        self.eyes = []
        for name, (place, yaw, pitch, fov) in CAMERAS.items():
            kind = self.world.get_blueprint_library().find("sensor.camera.rgb")
            kind.set_attribute("image_size_x", "800")
            kind.set_attribute("image_size_y", "480")
            kind.set_attribute("fov", str(fov))
            kind.set_attribute("motion_blur_intensity", "0")   
            eye = self.world.spawn_actor(kind, carla.Transform(place, carla.Rotation(yaw=yaw, pitch=pitch)),
                                         attach_to=self.car)
            eye.listen(lambda image, name=name: self.images[name].__setitem__(image.frame, image))
            self.eyes.append(eye)
        self.default_weather = self.world.get_weather()

    def settings(self, sync):
        s = self.world.get_settings()
        s.synchronous_mode = sync
        s.fixed_delta_seconds = STEP if sync else None
        s.no_rendering_mode = False
        self.world.apply_settings(s)

    def new_weather(self):
        """Half the episodes use the town's own weather, which is also what the exam uses."""
        w = carla.WeatherParameters
        other = [w.ClearNoon, w.CloudyNoon, w.WetNoon, w.SoftRainNoon, w.ClearSunset, w.CloudySunset]
        self.world.set_weather(self.default_weather if random.random() < 0.5 else random.choice(other))

    def pictures(self):
        """This tick's image from every camera (BGR)."""
        frame, began, out = self.world.frame, time.time(), {}
        for name, images in self.images.items():
            while frame not in images:
                if time.time() - began > 10:
                    raise NoPictures("the cameras stopped sending pictures")
                time.sleep(0.001)
            image = images[frame]
            out[name] = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)[:, :, :3].copy()
        return out

    def forget(self):
        for images in self.images.values():
            for old in [k for k in list(images) if k <= self.world.frame]:
                images.pop(old, None)

    def close(self):
        try:
            for eye in self.eyes:
                eye.stop()
                eye.destroy()
            self.world.set_weather(self.default_weather)
        except RuntimeError:
            pass
        super().close()


class Saver:
    """Holds frames until their next 2 s are known, then writes the pictures and the row."""
    def __init__(self):
        os.makedirs(FOLDER, exist_ok=True)
        path = FOLDER / "data.csv"
        new = not path.exists()
        self.file = open(path, "a", newline="")
        self.writer = csv.writer(self.file)
        if new:
            self.writer.writerow(COLUMNS)
        self.pool = ThreadPoolExecutor(6)
        self.jobs = deque()
        self.waiting = deque()
        self.meters = []          # distance driven after every step of this episode
        self.saved = self.skipped = 0

    def new_episode(self):
        self.waiting.clear()
        self.meters = []

    def add(self, name, row, lane, pictures):
        self.waiting.append((len(self.meters) - 1, name, row, lane, pictures))

    def flush(self, hold):
        """Write every frame at least `hold` steps old."""
        while self.waiting and len(self.meters) - 1 - self.waiting[0][0] >= hold:
            step, name, row, lane, pictures = self.waiting.popleft()
            ahead = [self.meters[step + f] - self.meters[step] for f in FUTURE]
            if row[1] < 0.3 and ahead[-1] < 0.3:       # parked at a light: keep 1 in 5
                self.skipped += 1
                if self.skipped % 5:
                    continue
            for camera, picture in pictures.items():
                self.jobs.append(self.pool.submit(cv2.imwrite, str(FOLDER / f"{name}_{camera}.jpg"), picture,
                                                  [cv2.IMWRITE_JPEG_QUALITY, 92]))
            self.writer.writerow([name] + row + [round(a, 3) for a in ahead] + lane)
            self.saved += 1
        while len(self.jobs) > 400:                    # don't let unwritten pictures pile up in memory
            self.jobs.popleft().result()

    def close(self):
        self.pool.shutdown()
        self.file.close()


def record_town(town, coach, device, saver, stop_at, totals):
    """Drive one town for CHUNK simulated seconds."""
    env = RecordEnv(town, seed=int(time.time()))
    session = f"{town}_{time.strftime('%m%d_%H%M%S')}"
    os.makedirs(FOLDER / session, exist_ok=True)
    stops = [(light, spot) for light, spot, _ in env.stops]
    try:
        obs = env.reset()
        env.new_weather()
        saver.new_episode()
        weave = 0.0
        shown = time.time()
        for count in range(int(CHUNK / STEP)):
            if time.time() > stop_at:
                break
            with torch.no_grad():
                ab, _ = coach(torch.from_numpy(obs[0][None]).to(device), torch.from_numpy(obs[1][None]).to(device))
            action = to_controls(ab[..., 0] / (ab[..., 0] + ab[..., 1]))[0].cpu().numpy()
            # Occasional steering bumps, so the data includes recovering from a drift
            if random.random() < STEP / 6:
                weave = random.uniform(-0.16, 0.16)
            weave *= 0.88
            action[0] = np.clip(action[0] + weave, -1, 1)
            obs, _, done, info = env.step(action)
            totals["steps"] += 1
            saver.meters.append(env.meters)

            path = env.points[env.step_on_route:env.step_on_route + 45]
            if not done and count % EVERY == 0 and len(path) > 2:
                here, v = env.car.get_transform(), env.car.get_velocity()
                speed = float(np.hypot(v.x, v.y))
                cars = [(a.get_transform(), a.bounding_box.extent, a.get_velocity().length()) for a in env.others]
                turns = [p[1].value for p in env.route[env.step_on_route:env.step_on_route + 12] if p[1].value in (1, 2, 3)]
                left = float(np.hypot(*np.diff(path, axis=0).T).sum())
                row = [town, speed, turns[0] if turns else 0, find_lead(path, here, cars)[1],
                       red_light_gap(path, stops, RED, here), here.location.x, here.location.y, here.rotation.yaw, left]
                row = [town] + [round(float(r), 3) for r in row[1:]]
                row[2] = int(row[2])
                lane = [round(float(p), 3) for p in lane_points(path, here, speed, AHEAD).ravel()]
                saver.add(f"{session}/{env.world.frame}", row, lane, env.pictures())
            env.forget()
            saver.flush(HOLD)

            if done:
                totals["ends"][info["end"]] += 1
                if info["end"] in ("arrived", "time up"):
                    saver.flush(FUTURE[-1])            # clean ending: keep all but the last 2 s
                obs = env.reset()
                env.forget()
                env.new_weather()
                saver.new_episode()
                weave = 0.0
            if time.time() - shown > 60:
                shown = time.time()
                driven = totals["steps"] * STEP
                print(f"  {town}: {saver.saved} moments saved, {driven / 3600:.2f} h driven, "
                      f"{driven / (time.time() - totals['began']):.1f}x real time")
        saver.flush(FUTURE[-1])
    finally:
        env.forget()
        env.close()
        saver.file.flush()


def main():
    hours = arg("--hours", 0.2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    coach = Coach().to(device).eval()
    coach.load_state_dict(torch.load(MODELS / "coach_best.pt", map_location=device))
    start_carla()
    saver = Saver()
    totals = {"steps": 0, "ends": Counter(), "began": time.time()}
    stop_at = time.time() + hours * 3600
    turn = 0
    try:
        while time.time() < stop_at:
            if shutil.disk_usage(FOLDER).free < MIN_FREE:
                print("stopping: less than 50 GB of disk space left")
                break
            town = TOWNS[turn % len(TOWNS)]
            turn += 1
            print(f"\n{town}")
            try:
                record_town(town, coach, device, saver, stop_at, totals)
            except NoPictures as problem:
                if saver.saved == 0:
                    print("No pictures from CARLA. It's probably a no-graphics one left over from coach training.\n"
                          "Close every CarlaUE4 in Task Manager and run this again.")
                    break
                print("problem with CARLA:", problem, "- moving on to the next town")
            except RuntimeError as problem:
                print("problem with CARLA:", problem, "- moving on to the next town")
                time.sleep(10)
                start_carla()
    except KeyboardInterrupt:
        print("\nstopping...")
    finally:
        saver.close()
        print(f"\nsaved {saver.saved} moments (4 pictures each) from {totals['steps'] * STEP / 3600:.2f} h of driving")
        print("episodes ended by: " + ", ".join(f"{k} {n}" for k, n in totals["ends"].most_common()))


if __name__ == "__main__":
    main()