"""The lane teacher. All it knows is how to get back to the middle of the lane."""
import math
import numpy as np

AHEAD = [3, 6, 9, 12, 16, 20, 25, 30]     # meters

def look(path, here):
    """Where I am compared to the lane: (meters along, sideways offset, lane directions, distances)."""
    hops = np.diff(path, axis=0)
    along = np.concatenate([[0], np.cumsum(np.hypot(hops[:, 0], hops[:, 1]))])
    facing = np.unwrap(np.arctan2(hops[:, 1], hops[:, 0]))
    facing = np.append(facing, facing[-1])
    me = np.array([here.location.x, here.location.y])
    ahead = np.array([math.cos(facing[0]), math.sin(facing[0])])
    start = float((me - path[0]) @ ahead)
    offset = me - (path[0] + ahead * start)
    return start, offset, facing, along

def lane_points(path, here, speed, marks):
    """Points at these distances ahead, easing back to the lane center if I've drifted. (ahead, right)"""
    start, offset, _, along = look(path, here)
    marks = np.array(marks, dtype=float)
    fade = np.exp(-marks / (4 + speed * 0.5))[:, None]
    where = np.column_stack([np.interp(start + marks, along, path[:, 0]), np.interp(start + marks, along, path[:, 1])])
    away = where + offset * fade - [here.location.x, here.location.y]
    yaw = math.radians(here.rotation.yaw)
    return np.column_stack([away[:, 0] * math.cos(yaw) + away[:, 1] * math.sin(yaw),
                            -away[:, 0] * math.sin(yaw) + away[:, 1] * math.cos(yaw)])

def lane_speed(path, pace):
    """Just keeps the car moving during school. The network never learns this number."""
    hops = np.diff(path[:13], axis=0)
    facing = np.unwrap(np.arctan2(hops[:, 1], hops[:, 0]))
    bend = np.degrees(np.abs(facing - facing[0]).max())
    return max(4.5, 12.0 * pace - bend * 0.2)

def how_lost(path, here):
    """(meters from the lane center, degrees turned away from the lane)."""
    _, offset, facing, _ = look(path, here)
    turned = (here.rotation.yaw - math.degrees(facing[0]) + 180) % 360 - 180
    return float(np.hypot(*offset)), abs(turned)