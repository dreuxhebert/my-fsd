"""Records jaywalk's built-in Rules driver with the Tesla-style camera rig, as training data for the camera network.

python -m coach.record --hours 0.2      short check
python -m coach.record --hours 8        overnight
Ctrl+C is safe; saved data is kept.

Writes data/jaywalk/rules/<city>_<time>/ and data/jaywalk/rules/data.csv. Labels: p0-p15 is the lane
ahead (where to drive), d0-d3 is how far the car travels in the next 0.5-2 s (how fast). Taking the
position from the lane instead of the driven path keeps small swerves out of the data.
"""
import csv
import os
import random
import shutil
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from car.sim import (EVERY, FUTURE, HOLD, HZ, MIN_FREE, lane_of, open_world, pictures_of, random_drive,
                     row_of, rules_view, save_pictures)
from paths import RULES, use_jaywalk

COLUMNS = (["frame", "town", "speed", "command", "car_gap", "light_gap", "x", "y", "yaw", "route_left"]
           + [f"d{i}" for i in range(4)] + [f"p{i}" for i in range(16)])


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


class Saver:
    """Holds frames until their next 2 s are known, then writes the pictures and the row."""
    def __init__(self):
        os.makedirs(RULES, exist_ok=True)
        path = RULES / "data.csv"
        new = not path.exists()
        self.file = open(path, "a", newline="")
        self.writer = csv.writer(self.file)
        if new:
            self.writer.writerow(COLUMNS)
        self.pool = ThreadPoolExecutor(6)
        self.jobs = deque()
        self.waiting = deque()
        self.meters = []
        self.saved = self.skipped = 0

    def new_episode(self):
        self.waiting.clear()
        self.meters = []

    def add(self, name, row, lane, pictures):
        self.waiting.append((len(self.meters) - 1, name, row, lane, pictures))

    def flush(self, hold):
        """Write every frame at least `hold` ticks old."""
        while self.waiting and len(self.meters) - 1 - self.waiting[0][0] >= hold:
            step, name, row, lane, pictures = self.waiting.popleft()
            ahead = [self.meters[step + f] - self.meters[step] for f in FUTURE]
            if row[1] < 0.3 and ahead[-1] < 0.3:       # parked at a light: keep 1 in 5
                self.skipped += 1
                if self.skipped % 5:
                    continue
            self.jobs.append(self.pool.submit(save_pictures, RULES, name, pictures))
            self.writer.writerow([name] + row + [round(a, 3) for a in ahead] + lane)
            self.saved += 1
        while len(self.jobs) > 400:
            self.jobs.popleft().result()

    def close(self):
        self.pool.shutdown()
        self.file.close()


def record_drive(scene, teacher, saver, stop_at, totals):
    """Drive one route until it ends or the hour budget runs out."""
    session = f"{scene.city}_{time.strftime('%m%d_%H%M%S')}"
    os.makedirs(RULES / session, exist_ok=True)
    weave = 0.0
    with open_world(scene) as world:
        teacher.reset(type("info", (), {"vehicle": world.vehicle})())
        saver.new_episode()
        saver.meters.append(world.state.driven)      # so the first frame has a starting point
        count = 0
        while not world.done and time.time() < stop_at:
            state = world.state
            control = teacher.act(rules_view(state))
            # Occasional steering bumps, so the data includes recovering from a drift
            if random.random() < 1 / 120:
                weave = random.uniform(-0.3, 0.3)
            weave *= 0.94
            control.steer = float(max(-1, min(1, control.steer + weave)))
            if count % EVERY == 0 and len(state.route) > 2:
                pictures = pictures_of(state)
                saver.add(f"{session}/{count}", row_of(state, scene.city), lane_of(state), pictures)
            state = world.tick(control)
            saver.meters.append(state.driven)
            saver.flush(HOLD)
            totals["steps"] += 1
            count += 1
        if world.done not in ("crash", "lost", "stuck"):     # after a mistake, the last 5 s are dropped
            saver.flush(FUTURE[-1])
        totals["ends"][world.score["end"] if world.score else "stopped"] += 1
        return world.score


def main():
    hours = arg("--hours", 0.2)
    use_jaywalk()
    from jaywalk.agents import Rules
    teacher = Rules()
    saver = Saver()
    totals = {"steps": 0, "ends": Counter(), "began": time.time()}
    stop_at = time.time() + hours * 3600
    picker = random.Random()
    try:
        while time.time() < stop_at:
            if shutil.disk_usage(RULES).free < MIN_FREE:
                print("stopping: less than 50 GB of disk space left")
                break
            try:
                scene = random_drive(picker)
            except RuntimeError as problem:
                print(problem)
                continue
            print(f"\n{scene.city}  {scene.start}  {scene.metres:.0f} m  turns {scene.turns or ['straight on']}")
            try:
                score = record_drive(scene, teacher, saver, stop_at, totals)
                driven = totals["steps"] / HZ
                print(f"  {saver.saved} moments saved, {driven / 3600:.2f} h driven, "
                      f"last score {score['score'] if score else '-'} ({score['end'] if score else '-'})")
            except Exception as problem:
                print("problem with jaywalk:", problem, "- picking another drive")
                time.sleep(2)
    except KeyboardInterrupt:
        print("\nstopping...")
    finally:
        saver.close()
        print(f"\nsaved {saver.saved} moments (7 pictures each) from {totals['steps'] / HZ / 3600:.2f} h of driving")
        print("episodes ended by: " + ", ".join(f"{k} {n}" for k, n in totals["ends"].most_common()))


if __name__ == "__main__":
    main()
