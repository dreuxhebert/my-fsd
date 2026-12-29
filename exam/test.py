"""The exam: the camera network drives a fixed set of jaywalk routes in NYC and SF.

python -m exam.test            run the exam
python -m exam.test --watch    open the FSD window while it drives

Trips are cached in exam/test_trips.json; results append to logs/jaywalk_exam.csv.
The camera network sees only cameras, speed and the route. The score uses jaywalk's own judge.
"""
import json
import os
import sys
import time
from dataclasses import replace
from car.cameras import CAMERAS
from car.sim import VEHICLE, make_scene, open_world
from driver.agent import Driver
from paths import EXAM, LOGS, MODELS, use_jaywalk

WATCH = "--watch" in sys.argv
LANE_EXIT = 1.5


def load_trips():
    saved = json.load(open(EXAM / "test_trips.json"))
    return saved["trips"]


def scene_of(trip):
    use_jaywalk()
    from jaywalk.scene import load
    if "scene" in trip:
        scene = load(trip["scene"])
        return replace(scene, seed=trip.get("seed", scene.seed), vehicle=VEHICLE)
    return make_scene(name=f"{trip['city']}_{trip['start'].replace(' ', '_')}", city=trip["city"],
                      start=trip["start"], metres=trip.get("metres", 300), turns=trip.get("turns", []),
                      seed=trip.get("seed", 0))


def drive_trip(trip, driver, watch=False):
    """Drive one trip; returns jaywalk's score plus lane-exit counts."""
    scene = scene_of(trip)
    driver.reset(type("info", (), {"vehicle": None, "cameras": {}, "hz": driver.hz})())
    lane_exits, out_of_lane = 0, False
    window = None
    if watch:
        from car.watch import VIEWS, Watch
        window = Watch()
    with open_world(scene, cameras=CAMERAS + (VIEWS if watch else [])) as world:
        driver.reset(type("info", (), {"vehicle": world.vehicle, "cameras": {}, "hz": driver.hz})())
        asked, control = 0, None
        while not world.done:
            state = world.state
            if asked % max(1, int(round(20 / driver.hz))) == 0:
                seen = type("seen", (), {"images": state.images, "speed": state.speed, "route": state.route})()
                control = driver.act(seen)
            asked += 1
            lane = state.lane
            if lane is not None:
                side = abs(lane["offset"])
                if side > LANE_EXIT and not out_of_lane:
                    lane_exits += 1
                    out_of_lane = True
                elif side < 0.8:
                    out_of_lane = False
            if window is not None:
                window.show(state, driver.pilot, driver.plan, control.brake > 0.05)
            state = world.tick(control)
        score = world.score
    if window is not None:
        window.close()
    score = dict(score)
    score["lane_exits"] = lane_exits
    score["city"] = scene.city
    score["metres"] = scene.metres
    return score


def main():
    if not os.path.exists(MODELS / "brain.pt"):
        raise SystemExit("no models/jaywalk/brain.pt yet. Train with python -m driver.train --fresh")
    use_jaywalk()
    trips = load_trips()
    print(f"exam: {len(trips)} jaywalk drives")
    driver = Driver()
    driver.setup()
    results = []
    began = time.time()
    try:
        for n, trip in enumerate(trips):
            r = drive_trip(trip, driver, WATCH)
            results.append(r)
            extra = []
            if r["lane_exits"]:
                extra.append(f"{r['lane_exits']} lane exits")
            if r["red_lights"]:
                extra.append(f"ran {r['red_lights']} red")
            name = trip.get("scene") or f"{trip['city']} {trip['start']}"
            print(f"trip {n + 1:2}: {r['end']:12} {r['score']:5.1f}  {r['route']:5.1f}% of {name}"
                  + (f"   ({', '.join(extra)})" if extra else ""))
    except KeyboardInterrupt:
        print("\nexam stopped early")

    if not results:
        return
    done = len(results)
    arrived = sum(r["end"] == "goal" for r in results)
    crashes = sum(r["end"] == "crash" for r in results)
    stuck = sum(r["end"] == "stuck" for r in results)
    slow = sum(r["end"] == "time" for r in results)
    lost = sum(r["end"] == "lost" for r in results)
    reds = sum(r["red_lights"] for r in results)
    exits = sum(r["lane_exits"] for r in results)
    mean = sum(r["score"] for r in results) / done
    print(f"\nEXAM ({done} drives, {(time.time() - began) / 60:.0f} min):")
    print(f"  arrived {arrived}/{done}, crashed {crashes}, stuck {stuck}, time {slow}, lost {lost}")
    print(f"  ran {reds} red lights, left the lane {exits} times, mean score {mean:.1f}")
    brain_time = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(MODELS / "brain.pt")))
    path = LOGS / "jaywalk_exam.csv"
    new = not path.exists()
    with open(path, "a") as f:
        if new:
            f.write("when,brain saved,trips,arrived,crashed,stuck,time,lost,red lights run,lane exits,score\n")
        f.write(f"{time.strftime('%m-%d %H:%M')},{brain_time},{done},{arrived},{crashes},{stuck},{slow},{lost},"
                f"{reds},{exits},{mean:.1f}\n")
    print("  saved to logs/jaywalk_exam.csv")


if __name__ == "__main__":
    main()
