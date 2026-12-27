"""The camera network drives and Rules labels what it should have done (automatic DAgger).

python -m coach.correct --hours 0.2     short check
python -m coach.correct --hours 3       a full round, then python -m driver.train
Ctrl+C is safe; saved data is kept.

The network sees cameras, speed and the route. Rules sees the simulator truth and writes the same
training row as coach.record, including where the car should go and how far it should travel.
Sessions are saved as data/jaywalk/rules/fix_<city>_<time>/. Each run adds a line to
logs/jaywalk_corrections.csv.
"""
import csv
import os
import random
import shutil
import sys
import time
from collections import Counter
from car.sim import (EVERY, HZ, MIN_FREE, lane_of, open_world, pictures_of, random_drive, row_of,
                     want_speed)
from coach.record import Saver, arg
from driver.agent import Driver
from driver.labels import teacher_plan
from paths import LOGS, MODELS, RULES, use_jaywalk

SMOOTH = 1 - (1 - 0.25) ** (10 / 60)


class LabelSaver(Saver):
    """Correction rows already know the next 2 s, because Rules says how far the car should travel."""
    def add_now(self, name, row, far, lane, pictures):
        from car.sim import save_pictures
        if row[1] < 0.3 and far[-1] < 0.3:
            self.skipped += 1
            if self.skipped % 5:
                return
        self.jobs.append(self.pool.submit(save_pictures, RULES, name, pictures))
        self.writer.writerow([name] + row + [round(a, 3) for a in far] + lane)
        self.saved += 1
        while len(self.jobs) > 400:
            self.jobs.popleft().result()


def correct_drive(scene, driver, teacher, saver, stop_at, totals):
    session = f"fix_{scene.city}_{time.strftime('%m%d_%H%M%S')}"
    os.makedirs(RULES / session, exist_ok=True)
    with open_world(scene) as world:
        teacher.reset(type("info", (), {"vehicle": world.vehicle})())
        driver.reset(type("info", (), {"vehicle": world.vehicle, "cameras": {}, "hz": driver.hz})())
        asked, control = 0, None
        while not world.done and time.time() < stop_at:
            state = world.state
            if asked % max(1, int(round(HZ / driver.hz))) == 0:
                seen = type("seen", (), {"images": state.images, "speed": state.speed, "route": state.route})()
                control = driver.act(seen)
            asked += 1
            if asked % EVERY == 0 and len(state.route) > 2:
                want = want_speed(teacher, state)
                far = teacher_plan(state.speed, want)
                pictures = pictures_of(state)
                saver.add_now(f"{session}/{asked}", row_of(state, scene.city), far, lane_of(state), pictures)
            before = state.driven
            state = world.tick(control)
            totals["meters"] += max(0.0, state.driven - before)
            totals["steps"] += 1
        totals["ends"][world.score["end"] if world.score else "stopped"] += 1
        return world.score


def main():
    hours = arg("--hours", 0.2)
    if not os.path.exists(MODELS / "brain.pt"):
        raise SystemExit("no models/jaywalk/brain.pt yet. Train with python -m driver.train --fresh")
    use_jaywalk()
    from jaywalk.agents import Rules
    driver = Driver()
    driver.setup()
    teacher = Rules()
    saver = LabelSaver()
    totals = {"steps": 0, "ends": Counter(), "meters": 0.0, "began": time.time()}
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
            print(f"\n{scene.city}  {scene.start}  {scene.metres:.0f} m")
            try:
                score = correct_drive(scene, driver, teacher, saver, stop_at, totals)
                print(f"  {saver.saved} moments saved, last {score['end'] if score else '-'} score {score['score'] if score else '-'}")
            except Exception as problem:
                print("problem with jaywalk:", problem, "- picking another drive")
                time.sleep(2)
    except KeyboardInterrupt:
        print("\nstopping...")
    finally:
        saver.close()
        print(f"\nsaved {saver.saved} corrected moments (7 pictures each) from {totals['meters'] / 1000:.1f} km")
        print("episodes ended by: " + ", ".join(f"{k} {n}" for k, n in totals["ends"].most_common()))
        new = not os.path.exists(LOGS / "jaywalk_corrections.csv")
        with open(LOGS / "jaywalk_corrections.csv", "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["when", "km", "moments", "arrived", "crash", "stuck", "lost", "time"])
            w.writerow([time.strftime("%m-%d %H:%M"), round(totals["meters"] / 1000, 2), saver.saved,
                        totals["ends"]["goal"], totals["ends"]["crash"], totals["ends"]["stuck"],
                        totals["ends"]["lost"], totals["ends"]["time"]])


if __name__ == "__main__":
    main()
