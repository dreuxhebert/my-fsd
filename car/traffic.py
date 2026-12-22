"""Traffic and route helpers: spawning traffic, stop points, lead-car and red-light gaps, safe speed.
Imported by car.cockpit, coach.coach_env and exam.test.
"""
import math
import random
import carla
import numpy as np

def add_traffic(client, world, count, my_spot):
    """Spawn traffic driven by CARLA's traffic manager."""
    manager = client.get_trafficmanager(8000)
    manager.set_global_distance_to_leading_vehicle(2.5)
    manager.set_hybrid_physics_mode(True)   # cheap physics beyond 60 m keeps the sim fast
    manager.set_hybrid_physics_radius(60.0)
    kinds = [k for k in world.get_blueprint_library().filter("vehicle.*")
             if k.has_attribute("base_type") and k.get_attribute("base_type") == "car"]
    spots = [s for s in world.get_map().get_spawn_points()
             if s.location.distance(my_spot.location) > 15]
    random.shuffle(spots)
    added = []
    for spot in spots[:count]:
        other = world.try_spawn_actor(random.choice(kinds), spot)
        if other:
            other.set_autopilot(True, 8000)
            added.append(other)
    print("added", len(added), "cars")
    return manager, added

def stop_waypoints(light):

    """The light's stop waypoints, advanced to the junction edge. CARLA's own sit several meters
    before the painted line; scenario_runner and Roach correct them the same way."""
    out = []
    for w in light.get_stop_waypoints():
        for _ in range(100):               # 50 m cap
            ahead = w.next(0.5)
            if w.is_junction or not ahead or ahead[0].is_junction:
                break
            w = ahead[0]
        out.append(w)
    return out

def load_lights(world):
    """(light, stop point) for every traffic light stop waypoint."""
    stops = []
    for light in world.get_actors().filter("traffic.traffic_light*"):
        for w in stop_waypoints(light):
            stops.append((light, np.array([w.transform.location.x, w.transform.location.y])))
    return stops

def how_far(path):
    """Cumulative distance along the path."""
    hops = np.hypot(*np.diff(path, axis=0).T)
    return np.concatenate([[0], np.cumsum(hops)])

def past_start(path, here):
    """Signed distance (m) of the ego past the first path point."""
    hop = path[1] - path[0]
    return float((np.array([here.location.x, here.location.y]) - path[0]) @ hop / max(np.hypot(*hop), 0.01))

def find_lead(path, here, cars):
    """Closest car on the route ahead: (index, bumper gap in m) or (None, 999)."""
    path = path[:30]
    along = how_far(path) - past_start(path, here)
    yaw = math.radians(here.rotation.yaw)
    lead, best = None, 999
    for n, (place, size, _) in enumerate(cars):
        x, y = place.location.x, place.location.y
        ahead = (x - here.location.x) * math.cos(yaw) + (y - here.location.y) * math.sin(yaw)
        if ahead < 0:
            continue
        away = np.hypot(path[:, 0] - x, path[:, 1] - y)
        i = int(away.argmin())
        gap = along[i] - 2.4 - size.x
        if away[i] < 1.0 + size.y and gap < best:
            lead, best = n, gap
    return lead, best

def red_light_gap(path, stops, red, here):
    """Meters from the front bumper to the next stop point on the route whose light is in `red`, else 999."""
    path = path[:25]
    along = how_far(path) - past_start(path, here)
    best = 999
    for light, spot in stops:
        away = np.hypot(path[:, 0] - spot[0], path[:, 1] - spot[1])
        i = int(away.argmin())
        gap = along[i] - 2.4
        if away[i] < 1.8 and -1 < gap < best and light.get_state() in red:
            best = gap
    return best

def safe_speed(gap, their_speed, leave):
    """Max speed that can still stop `leave` m short of the gap at a comfortable 2.5 m/s^2."""
    room = max(gap - leave, 0)
    return math.sqrt(2 * 2.5 * room + their_speed ** 2) if gap > leave else 0.0
