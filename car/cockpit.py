import math
import os
import random
import sys
import time
import carla
import numpy as np
import pygame
from driver.pilot import Pilot
from car.recorder import Recorder
from car.traffic import add_traffic, load_lights, find_lead, red_light_gap, safe_speed
from car.screen import SIZES, load_lanes, draw_screen, put_in_car
from paths import MODELS, LOGS
sys.path.append(r"C:\CARLA\PythonAPI\carla")
from agents.navigation.global_route_planner import GlobalRoutePlanner

WIDTH, HEIGHT = 1280, 720
SEAT = carla.Location(x=-0.1, y=-0.35, z=1.25)
CHASE = carla.Transform(carla.Location(x=-6, z=2.8), carla.Rotation(pitch=-12))
SAFETY = False  # True = the simulator brakes for cars and red lights. Off, so I see its real mistakes and fix them
TRAFFIC = 15
RATE = 30  # frames per second, try 60 if it runs well
TOWN = "Town10HD"  # Town01 to Town05 or Town10HD. Or pick one when starting: python -m car.cockpit --town Town03
if "--town" in sys.argv:
    TOWN = sys.argv[sys.argv.index("--town") + 1]
NAMES = ["Follow road", "Turn left", "Turn right", "Go straight"]

# ---------- load the network ----------
pilot = Pilot() if os.path.exists(MODELS / "brain.pt") else None
if pilot is None:
    print("no models/brain.pt yet, so FSD won't turn on. Run python -m driver.school first.")

# ---------- connect to CARLA ----------
client = carla.Client("localhost", 2000)
client.set_timeout(60.0)   # switching towns can take a while
world = client.get_world()

def lock_step(on):
    """When on, CARLA waits for us to ask for each frame instead of racing ahead."""
    settings = world.get_settings()
    settings.synchronous_mode = on
    settings.fixed_delta_seconds = 1 / RATE if on else None
    world.apply_settings(settings)

lock_step(False)
if TOWN not in world.get_map().name:
    print(f"loading {TOWN}, this can take up to a minute...")
    world = client.load_world(TOWN)
    time.sleep(2)
print("town:", TOWN)
client.set_timeout(10.0)
for old_car in world.get_actors().filter("vehicle.*"):
    old_car.destroy()
time.sleep(1)

library = world.get_blueprint_library()
world_map = world.get_map()
spots = world_map.get_spawn_points()
planner = GlobalRoutePlanner(world_map, 2.0)
road = np.array([[w.transform.location.x, w.transform.location.y] for w in world_map.generate_waypoints(3.0)])
lanes = load_lanes(world_map)
stops = load_lights(world)
world.freeze_all_traffic_lights(False)   # in case school.py got closed early
RED = (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow)

# ---------- window, sound, controller ----------
pygame.mixer.pre_init(44100, -16, 2)
pygame.init()
window = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("My FSD")
font = pygame.font.SysFont("segoeui", 28)
pad = None
if pygame.joystick.get_count() > 0:
    pad = pygame.joystick.Joystick(0)
    print("controller:", pad.get_name())

def tone(notes):
    parts = []
    for note in notes:
        t = np.arange(int(44100 * 0.12)) / 44100
        parts.append(np.sin(2 * np.pi * note * t) * np.exp(-t * 12) * 12000)
    wave = np.concatenate(parts).astype(np.int16)
    return pygame.sndarray.make_sound(np.column_stack([wave, wave]))

sound_on = tone([660, 880])
sound_off = tone([880, 660])
sound_rec = tone([520, 520])
sound_bad = tone([300, 220, 160])

# ---------- car and cameras ----------
my_spot = random.choice(spots)
tesla = library.find("vehicle.tesla.model3")
tesla.set_attribute("role_name", "hero")
car = world.spawn_actor(tesla, my_spot)
car.set_simulate_physics(False)   # hold it in the air until the ground under it has loaded (big maps load in pieces)
traffic = []
frames = {}

def to_rgb(image):
    raw = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    return raw[:, :, 2::-1].copy()

def see(image):
    frames["eye"] = to_rgb(image)

def show(image):
    frames["view"] = to_rgb(image)

def make_camera(width, height, place, tick, callback, yaw=0, pitch=0, fov=90):
    kind = library.find("sensor.camera.rgb")
    kind.set_attribute("image_size_x", str(width))
    kind.set_attribute("image_size_y", str(height))
    kind.set_attribute("sensor_tick", str(tick))
    kind.set_attribute("fov", str(fov))
    camera = world.spawn_actor(kind, carla.Transform(place, carla.Rotation(yaw=yaw, pitch=pitch)), attach_to=car)
    camera.listen(callback)
    return camera

eye = make_camera(400, 240, carla.Location(x=1.5, z=1.6), 0.05, see)
view = make_camera(WIDTH, HEIGHT, SEAT, 0.0, show)
recorder = Recorder()
rec_eyes = [
    make_camera(400, 240, carla.Location(x=0.4, y=-1.1, z=1.3), 0.1, recorder.camera("left"), yaw=-80, pitch=-5, fov=100),
    make_camera(400, 240, carla.Location(x=0.4, y=1.1, z=1.3), 0.1, recorder.camera("right"), yaw=80, pitch=-5, fov=100),
    make_camera(400, 240, carla.Location(x=-2.2, z=1.4), 0.1, recorder.camera("back"), yaw=180, pitch=-5, fov=100),
    make_camera(400, 240, carla.Location(x=1.5, z=1.6), 0.1, recorder.camera("front")),
]
crashed = []
bumper = world.spawn_actor(library.find("sensor.other.collision"), carla.Transform(), attach_to=car)
bumper.listen(lambda event: crashed.append((event.other_actor.id, event.other_actor.type_id)))
def find_ground(spot):
    """Height of the road at a spot, or None if that part of the map hasn't loaded yet.
    Looks 1000 m up and down, because on big maps the spawn height can be off from the real road.
    If there are several roads (like an overpass), it takes the one closest to the spawn height."""
    top = carla.Location(spot.location.x, spot.location.y, spot.location.z + 1000)
    bottom = carla.Location(spot.location.x, spot.location.y, spot.location.z - 1000)
    roads = [p.location.z for p in world.cast_ray(top, bottom) if str(p.label).split(".")[-1] in ("Roads", "RoadLines")]
    if not roads:
        return None
    return min(roads, key=lambda z: abs(z - spot.location.z))

# Wait for the road under the car to exist, then set it down and turn physics on
ground = None
waited = False
began = time.time()
world.get_spectator().set_transform(carla.Transform(my_spot.location + carla.Location(z=3), my_spot.rotation))
while ground is None and time.time() - began < 90:
    world.wait_for_tick()     # normal mode while loading, the same way CARLA's own manual_control.py does it
    ground = find_ground(my_spot)
    if ground is None:
        if not waited:
            print("waiting for the city to load under the car...")
            waited = True
        time.sleep(0.05)
if ground is None:
    print("never found the ground under the car, putting it down anyway")
else:
    place = my_spot.location
    car.set_transform(carla.Transform(carla.Location(place.x, place.y, ground + 0.3), my_spot.rotation))
    print(f"ground found after {time.time() - began:.1f} seconds (spawn height {my_spot.location.z:.1f} m, road height {ground:.1f} m)")
car.set_simulate_physics(True)
for _ in range(20):
    world.wait_for_tick()


manager, traffic = add_traffic(client, world, TRAFFIC, my_spot)
lock_step(True)
manager.set_synchronous_mode(True)
for _ in range(10):
    world.tick()


# ---------- navigation ----------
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

def new_goal(here):
    """A destination the network can reach without changing lanes (it can't change lanes yet)."""
    for _ in range(200):
        goal = random.choice(spots).location
        route = planner.trace_route(here, goal)
        if len(route) > 100 and not any(p[1].value in (5, 6) for p in route) and not hidden_lane_change(route):
            break
    return goal, route

def draw_map(here, path):
    x, y = here.location.x, here.location.y
    yaw = math.radians(here.rotation.yaw)

    def to_map(points):
        away = points - np.array([x, y])
        ahead = away @ np.array([math.cos(yaw), math.sin(yaw)])
        side = away @ np.array([-math.sin(yaw), math.cos(yaw)])
        return np.column_stack([110 + side * 1.6, 150 - ahead * 1.6])

    panel = pygame.Surface((220, 220))
    panel.fill((25, 25, 30))
    near = road[np.abs(road - np.array([x, y])).max(1) < 150]
    for point in to_map(near).tolist():
        pygame.draw.circle(panel, (95, 95, 105), point, 5)
    if len(path) > 1:
        pygame.draw.lines(panel, (60, 140, 255), False, to_map(path).tolist(), 5)
    end = np.clip(to_map(np.array([[goal.x, goal.y]]))[0], 8, 212).tolist()
    pygame.draw.circle(panel, (235, 70, 70), end, 7)
    pygame.draw.polygon(panel, (255, 255, 255), [(110, 140), (103, 158), (117, 158)])
    window.blit(panel, (WIDTH - 240, HEIGHT - 240))

goal, route = new_goal(car.get_transform().location)
step = 0
fsd = False
reverse = False
first_person = True
look = 0.0
layouts = ["split", "car", "map"]
layout = 0
split = SIZES["split"]
key_steer = 0.0
smooth_steer = 0.0
plan = None
standing = nudge_frames = 0
saves = nudges = hits = 0
last_touch = 0.0         # last time the car was touching something
last_thing = None        # what it was touching
saving = False
armed = False            # stopped and let go of the brake, so the next press backs up
teaching = False         # I took over, so my driving is being saved
gas_free = False
takeovers = 0
paused = 0.0
fsd_meters = 0.0
last_plan = time.time()
others = []
last_check = 0
clock = pygame.time.Clock()
carla_time = my_time = 0.0
count = 0

def ease(amount):
    """Same smoothness no matter what RATE is."""
    return 1 - (1 - amount) ** (60 / RATE)

running = True

# ---------- main loop ----------
try:
    while running:
        began = time.time()
        world.tick()
        carla_time += time.time() - began
        began = time.time()

        # buttons
        toggle = False
        rec_button = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                if event.key == pygame.K_f:
                    toggle = True
                if event.key == pygame.K_q:
                    reverse = not reverse
                if event.key == pygame.K_v:
                    first_person = not first_person
                if event.key == pygame.K_r:
                    rec_button = True
                if event.key == pygame.K_m:
                    layout = (layout + 1) % 3
            if event.type == pygame.JOYBUTTONDOWN:
                if event.button == 0:
                    toggle = True
                if event.button == 1:
                    reverse = not reverse
                if event.button == 10:
                    rec_button = True
                if event.button == 2:
                    layout = (layout + 1) % 3
                if event.button == 3:
                    first_person = not first_person

        # my driving input
        keys = pygame.key.get_pressed()
        key_steer += ((keys[pygame.K_d] - keys[pygame.K_a]) * 0.6 - key_steer) * ease(0.1)
        my_steer = key_steer
        my_gas = 0.7 if keys[pygame.K_w] else 0.0
        my_brake = 0.8 if keys[pygame.K_s] else 0.0
        if pad:
            stick = pad.get_axis(0)
            if abs(stick) > 0.08:
                my_steer = stick * abs(stick) * 0.7
            left, right = pad.get_axis(4), pad.get_axis(5)
            if right != 0:
                my_gas = max(my_gas, (right + 1) / 2)
            if left != 0:
                my_brake = max(my_brake, (left + 1) / 2)

        smooth_steer += (my_steer - smooth_steer) * ease(0.2)

        # camera view
        want = (keys[pygame.K_RIGHT] - keys[pygame.K_LEFT]) * 100
        if pad and abs(pad.get_axis(2)) > 0.1:
            want = pad.get_axis(2) * 100
        look += (want - look) * ease(0.12)
        if first_person:
            view.set_transform(carla.Transform(SEAT, carla.Rotation(yaw=look)))
        else:
            view.set_transform(CHASE)

        # where am I on the route
        here = car.get_transform()
        nearby = range(step, min(step + 15, len(route)))
        step = min(nearby, key=lambda i: route[i][0].transform.location.distance(here.location))
        off = route[step][0].transform.location.distance(here.location)
        if step >= len(route) - 5:
            print("arrived! picking a new destination")
            goal, route = new_goal(here.location)
            step = 0
        elif off > 8 and time.time() - last_plan > 2:
            print("rerouting", "(FSD was driving)" if fsd else "(you were driving)")
            last_plan = time.time()
            route = planner.trace_route(here.location, goal)
            step = 0
            if len(route) < 10 or any(p[1].value in (5, 6) for p in route) or hidden_lane_change(route):
                goal, route = new_goal(here.location)

        turns = [p[1].value for p in route[step:step + 12] if p[1].value in (1, 2, 3)]
        command = turns[0] if turns else 0

        # FSD on and off
        if toggle and pilot and "eye" in frames:
            fsd = not fsd
            reverse = gas_free = False
            if fsd:
                pilot.steer = smooth_steer
                if recorder.on:
                    recorder.stop()
                    print("FSD is back on, saved so far:", recorder.saved)
                teaching = False
            (sound_on if fsd else sound_off).play()
        elif fsd and (my_brake > 0.1 or abs(my_steer) > 0.15 or gas_free and my_gas > 0.2):
            fsd = False
            teaching = True
            takeovers += 1
            smooth_steer = pilot.steer       # no jerk when I grab it
            crashed.clear()
            recorder.start(takeover=True)
            sound_off.play()
            print(f"takeover {takeovers}: you were {'steering' if abs(my_steer) > 0.15 else 'braking' if my_brake > 0.1 else 'speeding up'}")
        if my_gas < 0.05:
            gas_free = True

        # other cars
        if time.time() - last_check > 1:
            last_check = time.time()
            others = [a for a in world.get_actors().filter("vehicle.*") if a.id != car.id]
        cars = [(a.get_transform(), a.bounding_box.extent, a.get_velocity().length()) for a in others]
        path = np.array([[p[0].transform.location.x, p[0].transform.location.y] for p in route[step:step + 100]])
        lead, gap = find_lead(path, here, cars)
        light = red_light_gap(path, stops, RED, here)

        # drive
        v = car.get_velocity()
        speed = math.sqrt(v.x**2 + v.y**2)
        status = NAMES[command]
        plan = None
        if fsd:
            steer, target_speed, plan = pilot.drive(frames["eye"], speed, command, ease(0.25))
            fsd_meters += speed / RATE

            # don't let it fall asleep when nothing is in the way
            clear = SAFETY and (lead is None or gap > 10) and light > 15
            standing = standing + 1 if speed < 0.3 and clear else 0
            if standing > RATE * 3:
                nudges += 1
                standing = 0
                nudge_frames = RATE * 2
            if nudge_frames > 0:
                nudge_frames -= 1
                target_speed = max(target_speed, 4.0)

            wanted = target_speed
            if SAFETY and lead is not None:
                limit = safe_speed(gap, cars[lead][2], 4)
                if limit < target_speed:
                    target_speed, status = limit, "Following car"
            if SAFETY and light < 999:
                limit = safe_speed(light, 0, 1)
                if limit < target_speed:
                    target_speed, status = limit, "Red light"
            stepping_in = wanted > target_speed + 2 and speed > target_speed + 1
            if stepping_in and not saving:
                saves += 1
            saving = stepping_in
            gas = min(0.7, (target_speed - speed) * 0.4) if speed < target_speed and target_speed > 0.5 else 0.0
            brake = min(1.0, (speed - target_speed) * 0.35) if speed > target_speed + 0.3 else 0.0
            if target_speed < 0.5:
                brake = max(brake, 0.5)
            car.apply_control(carla.VehicleControl(throttle=gas, steer=steer, brake=brake))
        else:
            # Auto reverse: stop, let go of the brake, press it again to back up. Gas goes forward again.
            if speed > 1:
                armed = False
            elif speed < 0.3 and my_brake < 0.1:
                armed = True
            if not reverse and armed and speed < 0.3 and my_brake > 0.3:
                reverse, armed = True, False
            elif reverse and speed < 0.3 and my_gas > 0.3:
                reverse, armed = False, False
            gas, brake = (my_brake, my_gas) if reverse else (my_gas, my_brake)
            car.apply_control(carla.VehicleControl(throttle=gas, steer=smooth_steer, brake=brake, reverse=reverse))

        # recording
        if rec_button:
            teaching = False
            if recorder.on:
                recorder.stop()
                sound_off.play()
                print("recording stopped, saved so far:", recorder.saved)
            elif fsd:
                print("turn FSD off first, the recording is for YOUR driving")
            else:
                crashed.clear()
                recorder.start()
                sound_rec.play()
                print("recording...")
        if recorder.on:
            if fsd:
                recorder.stop()
                print("FSD turned on, recording stopped")
            elif crashed:
                paused = time.time()
                print("crashed into", crashed[0][1], "- threw away the last", recorder.throw_away(), "pictures and stopped")
                recorder.stop()
                sound_bad.play()
            elif off > (8 if teaching else 4):
                if recorder.throw_away():
                    print("off route, not saving until you're back on it")
                recorder.now = None
            elif reverse:
                recorder.now = None
            else:
                recorder.now = (smooth_steer, my_gas, my_brake, speed, command, min(gap, 999), min(light, 999),
                                here.location.x, here.location.y, here.rotation.yaw)
            recorder.write()
        elif teaching and time.time() - paused > 3 and not crashed:
            recorder.start(takeover=True)      # back to learning after a crash
        # One crash = one hit. Still touching the same thing counts as the same crash.
        # It's a new hit only if it's something different, or it was clear of everything for 1.5 seconds.
        if crashed:
            thing, name = crashed[-1]
            if fsd and (thing != last_thing or time.time() - last_touch > 1.5):
                hits += 1
                print("FSD hit", name)
            last_thing = thing
            last_touch = time.time()
        crashed.clear()

        # what the camera alone noticed
        sees = []
        if fsd and pilot.car is not None:
            sees.append(f"Sees car: {pilot.car * 3.28:.0f} ft")
        if fsd and pilot.red is not None:
            sees.append(f"Sees red light: {pilot.red * 3.28:.0f} ft")

        # draw everything
        if "view" in frames:
            picture = frames["view"].copy()
            if first_person:
                size = SIZES[layouts[layout]]
                split += (size - split) * ease(0.2)
                if abs(size - split) < 1:
                    split = size
                panel = draw_screen(split, here, lanes, road, cars, path, plan, goal, speed * 2.237, fsd, brake > 0.05, lead, sees, status, font)
                put_in_car(picture, panel, look)
            window.blit(pygame.surfarray.make_surface(picture.swapaxes(0, 1)), (0, 0))
        if not first_person:
            color = (60, 140, 255) if fsd else (170, 170, 170)
            gear = "R" if reverse else "D"
            window.blit(font.render(f"{speed * 2.237:.0f} mph   {gear}", True, (255, 255, 255)), (30, HEIGHT - 60))
            window.blit(font.render("FSD ON" if fsd else "FSD off (X or F)", True, color), (30, HEIGHT - 100))
            window.blit(font.render(status, True, (255, 255, 255)), (WIDTH - 240, HEIGHT - 285))
            draw_map(here, path)
        if recorder.on:
            good = recorder.now is not None
            pygame.draw.circle(window, (235, 50, 50) if good else (150, 150, 150), (WIDTH // 2 - 95, 34), 10)
            words = ("Learning from you" if teaching else f"REC  {recorder.saved / 600:.1f} min") if good else "REC paused"
            window.blit(font.render(words, True, (255, 255, 255)), (WIDTH // 2 - 75, 14))
        pygame.display.flip()
        my_time += time.time() - began
        count += 1
        if count == RATE * 5:
            print(f"CARLA {carla_time / count * 1000:.0f} ms, my code {my_time / count * 1000:.0f} ms, {clock.get_fps():.0f} fps")
            carla_time = my_time = 0.0
            count = 0
        clock.tick(RATE)
finally:
    manager.set_synchronous_mode(False)
    lock_step(False)
    recorder.close()
    if fsd_meters > 50:
        miles = fsd_meters / 1609
        print(f"Town: {TOWN}. FSD drove {miles:.2f} miles. You took over {takeovers} times, it hit {hits} things.")
        print(f"MILES PER TAKEOVER: {miles / max(takeovers, 1):.2f}")
        if SAFETY:
            print(f"Safety check stepped in {saves} times, woke it up {nudges} times.")
        new = not os.path.exists(LOGS / "takeovers.csv")
        with open(LOGS / "takeovers.csv", "a") as f:
            if new:
                f.write("when,miles,takeovers,hits,miles per takeover\n")
            f.write(f"{time.strftime('%m-%d %H:%M')},{miles:.2f},{takeovers},{hits},{miles / max(takeovers, 1):.2f}\n")
    print("total saved:", recorder.saved, "pictures")
    for sensor in [eye, view, bumper] + rec_eyes:
        sensor.stop()
        sensor.destroy()
    client.apply_batch([carla.command.DestroyActor(a) for a in traffic])
    car.destroy()
    pygame.quit()