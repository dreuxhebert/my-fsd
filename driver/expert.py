"""Lane-keeping expert for lane school: lane-center labels and recovery steering. Imported by driver.school."""
import math
import numpy as np

AHEAD = [3, 6, 9, 12, 16, 20, 25, 30]     # m, label points along the lane

def look(path, here):
    """Ego relative to the lane path: (distance along, lateral offset vector, lane headings, cumulative distances)."""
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
    """Lane points `marks` m ahead in the ego frame (ahead, right), easing from the current offset back to center."""
    start, offset, _, along = look(path, here)
    marks = np.array(marks, dtype=float)
    fade = np.exp(-marks / (4 + speed * 0.5))[:, None]
    where = np.column_stack([np.interp(start + marks, along, path[:, 0]), np.interp(start + marks, along, path[:, 1])])
    away = where + offset * fade - [here.location.x, here.location.y]
    yaw = math.radians(here.rotation.yaw)
    return np.column_stack([away[:, 0] * math.cos(yaw) + away[:, 1] * math.sin(yaw),
                            -away[:, 0] * math.sin(yaw) + away[:, 1] * math.cos(yaw)])

def lane_speed(path, pace):
    """Cruise speed during school, slower in bends. Not a training label."""
    hops = np.diff(path[:13], axis=0)
    facing = np.unwrap(np.arctan2(hops[:, 1], hops[:, 0]))
    bend = np.degrees(np.abs(facing - facing[0]).max())
    return max(4.5, 12.0 * pace - bend * 0.2)

def how_lost(path, here):
    """(offset from lane center in m, heading error in degrees)."""
    _, offset, facing, _ = look(path, here)
    turned = (here.rotation.yaw - math.degrees(facing[0]) + 180) % 360 - 180
    return float(np.hypot(*offset)), abs(turned)