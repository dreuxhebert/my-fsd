"""The exam: FSD drives the same 20 trips in the test town by itself, and the simulator grades it.

python -m exam.test            run the exam (about 20 to 40 minutes)
python -m exam.test --watch    same, but CARLA's window follows the car so you can watch

No window, no controller, no takeovers. Close cockpit.py first.
The trips are picked once and saved in test_trips.json, so every run is the same exam.
Results are added to test_results.csv, one line per run.
"""
import json
import math
import os
import random
import sys
import time
import carla
import numpy as np
from driver.pilot import Pilot, pedals
from car.traffic import add_traffic, load_lights, how_far, past_start
from paths import MODELS, LOGS, EXAM
sys.path.append(r"C:\CARLA\PythonAPI\carla")
from agents.navigation.global_route_planner import GlobalRoutePlanner

TOWN = "Town05"        # the test town. Never record, take over or run lane school here
TRIPS = 20
TRAFFIC = 15
SEED = 5               # same traffic every run, so runs are fair to compare
STEP = 0.05            # seconds of driving per frame
LANE_EXIT = 1.5        # meters off the middle of the lane that counts as leaving it
VERSION = 2            # bump when the way trips are picked changes, so test_trips.json gets re-picked
WATCH = "--watch" in sys.argv

# ---------- connect and load the test town ----------
client = carla.Client("localhost", 2000)
client.set_timeout(60.0)
world = client.get_world()

def lock_step(on):
    settings = world.get_settings()
    settings.synchronous_mode = on
    settings.fixed_delta_seconds = STEP if on else None
    world.apply_settings(settings)

lock_step(False)
if TOWN not in world.get_map().name:
    print(f"loading {TOWN}, this can take up to a minute...")
    world = client.load_world(TOWN)
    time.sleep(2)
client.set_timeout(20.0)
for old in world.get_actors().filter("vehicle.*"):
    old.destroy()
time.sleep(1)
world.freeze_all_traffic_lights(False)

library = world.get_blueprint_library()
world_map = world.get_map()
spots = world_map.get_spawn_points()
planner = GlobalRoutePlanner(world_map, 2.0)
stops = load_lights(world)

# ---------- the 20 trips ----------
def hidden_lane_change(route):
    """Same check as cockpit.py: the route slides over 1.5 m sideways in one step."""
    for (a, _), (b, _) in zip(route, route[1:]):
        ahead = a.transform.get_forward_vector()
        dx = b.transform.location.x - a.transform.location.x
        dy = b.transform.location.y - a.transform.location.y
        if abs(ahead.x * dy - ahead.y * dx) > 1.5:
            return True
    return False

def good_route(route, start):
    """300 m to 1 km, no lane changes (the network can't do them yet), and the route has to begin
    right where the car is parked, in the same lane, pointing the same way."""
    if not (150 <= len(route) <= 500):
        return False
    first = route[0][0].transform
    if first.location.distance(start.location) > 1.5:
        return False
    turn = abs((first.rotation.yaw - start.rotation.yaw + 180) % 360 - 180)
    return turn < 20 and not any(p[1].value in (5, 6) for p in route) and not hidden_lane_change(route)

def make_trips():
    picker = random.Random(SEED)
    trips = []
    for _ in range(20000):
        if len(trips) == TRIPS:
            break
        a, b = picker.randrange(len(spots)), picker.randrange(len(spots))
        if a == b or any(a == t["start"] for t in trips):
            continue
        if good_route(planner.trace_route(spots[a].location, spots[b].location), spots[a]):
            trips.append({"start": a, "goal": b})
    return trips

saved = json.load(open(EXAM / "test_trips.json")) if os.path.exists(EXAM / "test_trips.json") else None
if saved and saved["town"] == TOWN and saved.get("version") == VERSION:
    trips = saved["trips"]
else:
    print("picking the 20 exam trips (only happens once)...")
    trips = make_trips()
    json.dump({"town": TOWN, "version": VERSION, "trips": trips}, open(EXAM / "test_trips.json", "w"), indent=1)
print(f"exam: {len(trips)} trips in {TOWN}")

# ---------- car, camera, crash sensor, traffic ----------
pilot = Pilot()
tesla = library.find("vehicle.tesla.model3")
tesla.set_attribute("role_name", "hero")
car = world.spawn_actor(tesla, spots[trips[0]["start"]])
kind = library.find("sensor.camera.rgb")
kind.set_attribute("image_size_x", "400")
kind.set_attribute("image_size_y", "240")
pictures = {}
eye = world.spawn_actor(kind, carla.Transform(carla.Location(x=1.5, z=1.6)), attach_to=car)
eye.listen(lambda image: pictures.__setitem__(image.frame, image))
crashed = []
bumper = world.spawn_actor(library.find("sensor.other.collision"), carla.Transform(), attach_to=car)
bumper.listen(lambda event: crashed.append(event.other_actor.type_id))

random.seed(SEED)
manager, traffic = add_traffic(client, world, TRAFFIC, spots[trips[0]["start"]])
manager.set_random_device_seed(SEED)
lock_step(True)
manager.set_synchronous_mode(True)

def tick():
    """Move the world one frame and return that frame's picture (RGB)."""
    frame = world.tick()
    began = time.time()
    while frame not in pictures:
        if time.time() - began > 10:
            raise RuntimeError("the camera stopped sending pictures")
        time.sleep(0.001)
    image = pictures.pop(frame)
    for old in [k for k in pictures if k < frame]:
        del pictures[old]
    raw = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    return raw[:, :, 2::-1].copy()

def stop_ahead(path, here):
    """The next traffic-light stop spot on my route (any color): (which one, meters to it), or (None, 999)."""
    path = path[:25]
    if len(path) < 2:
        return None, 999
    along = how_far(path) - past_start(path, here)
    best, gap_best = None, 999
    for n, (light, spot) in enumerate(stops):
        away = np.hypot(path[:, 0] - spot[0], path[:, 1] - spot[1])
        i = int(away.argmin())
        gap = along[i] - 2.4
        if away[i] < 1.8 and -1 < gap < gap_best:
            best, gap_best = n, gap
    return best, gap_best

def side_offset(waypoint, here):
    """Meters left or right of the middle of the lane."""
    ahead = waypoint.transform.get_forward_vector()
    dx = here.location.x - waypoint.transform.location.x
    dy = here.location.y - waypoint.transform.location.y
    return ahead.x * dy - ahead.y * dx

def place_car(spot):
    """Put the car at a trip's start, waiting for other cars to clear the spot first."""
    for _ in range(int(10 / STEP)):
        near = [a for a in world.get_actors().filter("vehicle.*")
                if a.id != car.id and a.get_location().distance(spot.location) < 8]
        if not near:
            break
        tick()
    car.set_target_velocity(carla.Vector3D(0, 0, 0))
    car.apply_control(carla.VehicleControl(brake=1.0))
    car.set_transform(spot)
    for _ in range(20):
        tick()
    crashed.clear()

def drive_trip(trip):
    """FSD drives one trip. Returns what happened."""
    start, goal = spots[trip["start"]], spots[trip["goal"]].location
    place_car(start)
    route = planner.trace_route(start.location, goal)
    length = len(route) * 2.0
    limit = length / 4 + 60          # averaging under 9 mph, lights included, is too slow
    pilot.steer = 0.0
    pilot.sure = {"car": 0.0, "red": 0.0}
    step = frames = still = 0
    meters = 0.0
    lane_exits = red_runs = 0
    out_of_lane = False
    last_stop, last_gap, last_red = None, 999, False
    smooth = 1 - (1 - 0.25) ** (STEP * 60)    # same steering smoothness as the cockpit
    picture = tick()
    result = "too slow"
    here = car.get_transform()
    if route[0][0].transform.location.distance(here.location) > 3:
        return {"result": "bad start (not counted)", "meters": 0.0, "seconds": 0.0, "route": length,
                "lane_exits": 0, "red_runs": 0}

    while frames * STEP < limit:
        here = car.get_transform()
        v = car.get_velocity()
        speed = math.hypot(v.x, v.y)
        nearby = range(step, min(step + 15, len(route)))
        step = min(nearby, key=lambda i: route[i][0].transform.location.distance(here.location))
        off = route[step][0].transform.location.distance(here.location)

        if crashed:
            result = "crashed into " + crashed[0]
            break
        if step >= len(route) - 5:
            result = "arrived"
            break
        if off > 8:
            result = "lost the route"
            break

        # left the lane? counts once until it's back near the middle
        side = abs(side_offset(route[step][0], here))
        if side > LANE_EXIT and not out_of_lane:
            lane_exits += 1
            out_of_lane = True
        elif side < 0.8:
            out_of_lane = False

        # ran a red? the stop spot it was about to reach is now behind it, and that light was red
        path = np.array([[p[0].transform.location.x, p[0].transform.location.y] for p in route[step:step + 100]])
        stop, gap = stop_ahead(path, here)
        if last_stop is not None and stop != last_stop and last_gap < 3 and last_red and speed > 1.0:
            red_runs += 1
        if stop is not None:
            red_now = stops[stop][0].get_state() == carla.TrafficLightState.Red
        else:
            red_now = False
        last_stop, last_gap, last_red = stop, gap, red_now

        # stuck? stopped 20 seconds with no red light close ahead (cars ahead count as stuck too, the
        # traffic manager's cars always move eventually)
        waiting_at_red = stop is not None and gap < 15 and red_now
        still = still + 1 if speed < 0.3 and not waiting_at_red else 0
        if still * STEP > 20:
            result = "stuck"
            break

        turns = [p[1].value for p in route[step:step + 12] if p[1].value in (1, 2, 3)]
        command = turns[0] if turns else 0
        steer, target_speed, _ = pilot.drive(picture, speed, command, smooth)
        gas, brake = pedals(target_speed, speed)
        car.apply_control(carla.VehicleControl(throttle=gas, steer=steer, brake=brake))
        meters += speed * STEP

        if WATCH:
            yaw = math.radians(here.rotation.yaw)
            spot = carla.Location(here.location.x - 8 * math.cos(yaw), here.location.y - 8 * math.sin(yaw), here.location.z + 4)
            world.get_spectator().set_transform(carla.Transform(spot, carla.Rotation(pitch=-15, yaw=here.rotation.yaw)))

        picture = tick()
        frames += 1

    car.apply_control(carla.VehicleControl(brake=1.0))
    return {"result": result, "meters": meters, "seconds": frames * STEP, "route": length,
            "lane_exits": lane_exits, "red_runs": red_runs}

# ---------- run the exam ----------
results = []
began = time.time()
try:
    for n, trip in enumerate(trips):
        r = drive_trip(trip)
        results.append(r)
        extra = []
        if r["lane_exits"]:
            extra.append(f"{r['lane_exits']} lane exits")
        if r["red_runs"]:
            extra.append(f"ran {r['red_runs']} red")
        print(f"trip {n + 1:2}: {r['result']:28} {r['meters']:5.0f} of {r['route']:.0f} m in {r['seconds']:4.0f} s"
              + (f"   ({', '.join(extra)})" if extra else ""))
finally:
    manager.set_synchronous_mode(False)
    lock_step(False)
    for sensor in (eye, bumper):
        sensor.stop()
        sensor.destroy()
    client.apply_batch([carla.command.DestroyActor(a) for a in traffic])
    car.destroy()

bad = [r for r in results if r["result"].startswith("bad start")]
if bad:
    print(f"\n{len(bad)} trips didn't start where the car was parked, so they don't count. Tell Claude.")
results = [r for r in results if not r["result"].startswith("bad start")]
if results:
    done = len(results)
    arrived = sum(r["result"] == "arrived" for r in results)
    crashes = sum(r["result"].startswith("crashed") for r in results)
    stuck = sum(r["result"] == "stuck" for r in results)
    slow = sum(r["result"] == "too slow" for r in results)
    lost = sum(r["result"] == "lost the route" for r in results)
    reds = sum(r["red_runs"] for r in results)
    exits = sum(r["lane_exits"] for r in results)
    km = sum(r["meters"] for r in results) / 1000
    trips_done = [r for r in results if r["result"] == "arrived"]
    mph = (sum(r["meters"] for r in trips_done) / max(sum(r["seconds"] for r in trips_done), 1)) * 2.237
    print(f"\nEXAM ({TOWN}, {done} trips, {(time.time() - began) / 60:.0f} min):")
    print(f"  arrived {arrived}/{done}, crashed {crashes}, stuck {stuck}, too slow {slow}, lost {lost}")
    print(f"  ran {reds} red lights, left the lane {exits} times in {km:.1f} km")
    print(f"  average speed on finished trips: {mph:.0f} mph")
    brain_time = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(MODELS / "brain.pt")))
    new = not os.path.exists(LOGS / "test_results.csv")
    with open(LOGS / "test_results.csv", "a") as f:
        if new:
            f.write("when,town,brain saved,trips,arrived,crashed,stuck,too slow,lost,red lights run,lane exits,km,mph\n")
        f.write(f"{time.strftime('%m-%d %H:%M')},{TOWN},{brain_time},{done},{arrived},{crashes},{stuck},{slow},{lost},"
                f"{reds},{exits},{km:.1f},{mph:.0f}\n")
    print("  saved to logs/test_results.csv")