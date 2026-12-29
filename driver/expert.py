"""Lane labels from a jaywalk route: 8 points ahead, in the car's frame (ahead, right)."""
import numpy as np

AHEAD = [3, 6, 9, 12, 16, 22, 30, 45]     # m, label points along the lane; 2 s at 50 mph


def along_route(route):
    """Route points with the car at the origin, plus distance along that polyline."""
    path = np.vstack([[0.0, 0.0], np.asarray(route, dtype=float).reshape(-1, 2)])
    hops = np.diff(path, axis=0)
    far = np.concatenate([[0.0], np.cumsum(np.hypot(hops[:, 0], hops[:, 1]))])
    return path, far


def lane_points(route, marks=AHEAD):
    """Lane points `marks` m ahead of the car, following the route it was given."""
    path, far = along_route(route)
    marks = np.asarray(marks, dtype=float)
    if far[-1] < marks[-1]:
        marks = np.minimum(marks, far[-1])
    return np.column_stack([np.interp(marks, far, path[:, 0]), np.interp(marks, far, path[:, 1])])


def route_left(route):
    """Metres of route still in the 60 m window, used to drop labels that would run past the end."""
    if len(route) < 2:
        return 0.0
    path, far = along_route(route)
    return float(far[-1])
