import math
import random
import carla
import numpy as np

def add_traffic(client, world, count, my_spot):
    """Spawn other cars and let CARLA's traffic manager drive them."""
    manager = client.get_trafficmanager(8000)
    manager.set_global_distance_to_leading_vehicle(2.5)
    manager.set_hybrid_physics_mode(True)   # cars far from me use cheap physics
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

def load_lights(world):
    """Every traffic light, with the spots where cars have to stop for it."""
    stops = []
    for light in world.get_actors().filter("traffic.traffic_light*"):
        for w in light.get_stop_waypoints():
            stops.append((light, np.array([w.transform.location.x, w.transform.location.y])))
    return stops

def how_far(path):
    """Distance along the route to each point."""
    hops = np.hypot(*np.diff(path, axis=0).T)
    return np.concatenate([[0], np.cumsum(hops)])

def past_start(path, here):
    """How far I am past (or before) the first route point, in meters."""
    hop = path[1] - path[0]
    return float((np.array([here.location.x, here.location.y]) - path[0]) @ hop / max(np.hypot(*hop), 0.01))

def find_lead(path, here, cars):
    """The closest car sitting on my route. Returns (which car, gap in meters)."""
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
    """Meters from my front bumper to the next red light on my route, or 999 if there isn't one."""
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
    """Fastest I can go and still brake gently in time."""
    room = max(gap - leave, 0)
    return math.sqrt(2 * 2.5 * room + their_speed ** 2) if gap > leave else 0.0
