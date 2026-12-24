"""The camera network drives and the coach takes over when it goes wrong (automatic DAgger).

python -m coach.coach_correct --hours 0.2     short check
python -m coach.coach_correct --hours 3       a full round, then python -m driver.train
Starts its own rendering CARLA on port 2000 if none is open. Ctrl+C is safe; saved data is kept.

Only the coach's part is saved, to data/coach/fix_<town>_<time>/ in the same format as coach_record, so
the network learns how to get out of the exact spots it drives itself into. Each run adds a line to
logs/corrections.csv; meters per takeover should go up from round to round.
"""
import csv
import os
import random
import shutil
import sys
import time
from collections import Counter
import cv2
import numpy as np
import torch
from car.traffic import find_lead, red_light_gap
from coach.coach_env import RED, STEP
from coach.coach_model import Coach, to_controls
from coach.coach_record import (AHEAD, CHUNK, EVERY, FOLDER, FUTURE, MIN_FREE, TOWNS, NoPictures, RecordEnv, Saver,
                                arg, start_carla)
from driver.expert import lane_points
from driver.pilot import Pilot, pedals
from paths import LOGS, MODELS

SMOOTH = 1 - (1 - 0.25) ** (STEP * 60)     # same steering smoothing as the cockpit and the exam
DRIFT = (0.4, 1.0)     # m off the lane center before the coach steps in, random each time to cover the whole range
TOO_FAST = 2.0         # m/s over the right speed: late braking for a turn, car or red light
TOO_SLOW = 4.0         # m/s under it ...
PATIENCE = 4.0         # ... for this many s: sitting at a green light, crawling
SHORTEST, LONGEST = 5.0, 12.0     # s the coach drives before handing back


def next_turn(env):
    turns = [p[1].value for p in env.route[env.step_on_route:env.step_on_route + 12] if p[1].value in (1, 2, 3)]
    return turns[0] if turns else 0


def add_moment(env, saver, session, town, stops, speed, pictures):
    """One row in coach_record's format."""
    path = env.points[env.step_on_route:env.step_on_route + 45]
    if len(path) < 3:
        return
    here = env.car.get_transform()
    cars = [(a.get_transform(), a.bounding_box.extent, a.get_velocity().length()) for a in env.others]
    numbers = [find_lead(path, here, cars)[1], red_light_gap(path, stops, RED, here), here.location.x,
               here.location.y, here.rotation.yaw, float(np.hypot(*np.diff(path, axis=0).T).sum())]
    row = [town, round(speed, 3), next_turn(env)] + [round(float(n), 3) for n in numbers]
    lane = [round(float(p), 3) for p in lane_points(path, here, speed, AHEAD).ravel()]
    saver.add(f"{session}/{env.world.frame}", row, lane, pictures)


def correct_town(town, pilot, coach, device, saver, stop_at, totals):
    """Drive one town for CHUNK simulated seconds."""
    env = RecordEnv(town, seed=int(time.time()))
    session = f"fix_{town}_{time.strftime('%m%d_%H%M%S')}"
    os.makedirs(FOLDER / session, exist_ok=True)
    stops = [(light, spot) for light, spot, _ in env.stops]

    def fresh_start():
        obs = env.reset()
        env.new_weather()
        env.off, env.right_speed = 0.0, 0.0
        pilot.steer = 0.0
        pilot.sure = {"car": 0.0, "red": 0.0}
        saver.new_episode()
        return obs

    try:
        obs = fresh_start()
        helping, slow, limit = 0, 0, random.uniform(*DRIFT)      # steps the coach has been driving, 0 = network
        shown = time.time()
        for count in range(int(CHUNK / STEP)):
            if time.time() > stop_at:
                break
            v = env.car.get_velocity()
            speed = float(np.hypot(v.x, v.y))

            if not helping:
                slow = slow + 1 if speed < env.right_speed - TOO_SLOW else 0
                why = ("drifting" if env.off > limit else "too fast" if speed > env.right_speed + TOO_FAST
                       else "too slow" if slow * STEP > PATIENCE else None)
                if why:
                    totals["why"][why] += 1
                    helping, slow = 1, 0
                    saver.new_episode()
            elif helping * STEP > LONGEST or helping * STEP > SHORTEST and env.off < 0.25:
                saver.flush(FUTURE[-1])          # the last 2 s have no known future, so they're dropped
                saver.new_episode()
                helping, limit = 0, random.uniform(*DRIFT)
                pilot.steer = env.last[0]

            if helping:
                with torch.no_grad():
                    ab, _ = coach(torch.from_numpy(obs[0][None]).to(device), torch.from_numpy(obs[1][None]).to(device))
                action = to_controls(ab[..., 0] / (ab[..., 0] + ab[..., 1]))[0].cpu().numpy()
            else:
                pictures = {name: cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for name, p in env.pictures().items()}
                steer, target_speed, _ = pilot.drive(pictures, speed, next_turn(env), SMOOTH)
                gas, brake = pedals(target_speed, speed)
                action = (steer, gas if gas > 0 else -brake)

            before = env.meters
            env.forget()
            obs, _, done, info = env.step(action)
            if helping:
                helping += 1
                saver.meters.append(env.meters)
                if not done and count % EVERY == 0:
                    v = env.car.get_velocity()
                    add_moment(env, saver, session, town, stops, float(np.hypot(v.x, v.y)), env.pictures())
            else:
                totals["meters"] += env.meters - before

            if done:
                if info["end"] in ("arrived", "time up"):
                    if helping:
                        saver.flush(FUTURE[-1])
                else:                            # a mistake while helping throws away that whole correction
                    totals["coach" if helping else "network"][info["end"]] += 1
                obs = fresh_start()
                helping, slow, limit = 0, 0, random.uniform(*DRIFT)
            if time.time() - shown > 60:
                shown = time.time()
                print(f"  {town}: {saver.saved} moments saved, {summary(totals)}")
        if helping:
            saver.flush(FUTURE[-1])
    finally:
        saver.new_episode()
        env.forget()
        env.close()
        saver.file.flush()


def summary(totals):
    times = sum(totals["why"].values()) + sum(totals["network"].values())
    return (f"network drove {totals['meters'] / 1000:.1f} km, coach stepped in {times} times "
            f"(every {totals['meters'] / max(times, 1):.0f} m)")


def main():
    hours = arg("--hours", 0.2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    coach = Coach().to(device).eval()
    coach.load_state_dict(torch.load(MODELS / "coach_best.pt", map_location=device))
    pilot = Pilot()
    start_carla()
    saver = Saver()
    totals = {"why": Counter(), "network": Counter(), "coach": Counter(), "meters": 0.0}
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
                correct_town(town, pilot, coach, device, saver, stop_at, totals)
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
        print(f"\nsaved {saver.saved} corrected moments (4 pictures each)")
        print(summary(totals))
        for name, what in (("why", "the coach stepped in for"), ("network", "too late to save it"),
                           ("coach", "the coach's own mistakes (not saved)")):
            print(f"  {what}: " + (", ".join(f"{k} {n}" for k, n in totals[name].most_common()) or "none"))
        new = not os.path.exists(LOGS / "corrections.csv")
        with open(LOGS / "corrections.csv", "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["when", "km", "meters per takeover", "drifting", "too fast", "too slow", "too late", "moments"])
            times = sum(totals["why"].values()) + sum(totals["network"].values())
            w.writerow([time.strftime("%m-%d %H:%M"), round(totals["meters"] / 1000, 2),
                        round(totals["meters"] / max(times, 1)), totals["why"]["drifting"], totals["why"]["too fast"],
                        totals["why"]["too slow"], sum(totals["network"].values()), saver.saved])


if __name__ == "__main__":
    main()