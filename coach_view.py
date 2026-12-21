import math
import cv2
import numpy as np

SIZE = 128        # pixels across
PPM = 4.0         # pixels per meter, so the view is 32 m wide
EGO_ROW = 24      # the car sits 24 pixels (6 m) above the bottom, so it sees 26 m ahead
CHANNELS = 9


class TownView:
    def __init__(self, world_map):
        """Draw the whole town's roads and lane lines once, as two big pictures. Each step just cuts out a piece."""
        points = world_map.generate_waypoints(1.0)
        xs = [w.transform.location.x for w in points]
        ys = [w.transform.location.y for w in points]
        self.x0, self.y0 = min(xs) - 60, min(ys) - 60
        width = int((max(xs) + 60 - self.x0) * PPM) + 1
        height = int((max(ys) + 60 - self.y0) * PPM) + 1
        self.road = np.zeros((height, width), np.uint8)
        self.lines = np.zeros((height, width), np.uint8)
        for w in points:
            half = w.lane_width / 2
            for n in w.next(1.0):
                a, b = self.pixel(w.transform.location), self.pixel(n.transform.location)
                cv2.line(self.road, a, b, 255, max(1, int(round(w.lane_width * PPM))))
                if w.is_junction:
                    continue        # no lane lines in the middle of intersections
                for side in (-half, half):
                    cv2.line(self.lines, self.pixel(w.transform.location, w.transform.get_right_vector(), side),
                             self.pixel(n.transform.location, n.transform.get_right_vector(), side), 255, 1)

    def pixel(self, location, right=None, side=0.0):
        """A spot in the world (optionally moved sideways) as a pixel in the big town pictures."""
        x, y = location.x, location.y
        if right is not None:
            x, y = x + right.x * side, y + right.y * side
        return int(round((x - self.x0) * PPM)), int(round((y - self.y0) * PPM))

    def draw(self, here, route, cars, lights):
        """here: the car's carla.Transform
        route: Nx2 array of route points (world x, y)
        cars: 3 lists (now, 0.5 s ago, 1 s ago) of 4x2 corner arrays (world x, y)
        lights: list of (4x2 corners of the stop line, state) with state 0 red, 1 yellow, 2 green"""
        view = np.zeros((CHANNELS, SIZE, SIZE), np.uint8)
        ex, ey = here.location.x, here.location.y
        yaw = math.radians(here.rotation.yaw)
        c, s = math.cos(yaw), math.sin(yaw)

        # road and lane lines: cut the piece around the car out of the big pictures, turned so the car points up
        rx, ry = (ex - self.x0) * PPM, (ey - self.y0) * PPM
        turn = np.array([[-s, c, SIZE / 2 + s * rx - c * ry],
                         [-c, -s, SIZE - EGO_ROW + c * rx + s * ry]], np.float32)
        view[0] = cv2.warpAffine(self.road, turn, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
        view[1] = cv2.warpAffine(self.lines, turn, (SIZE, SIZE), flags=cv2.INTER_NEAREST)

        def to_view(points):
            """World x, y points to pixels in this view."""
            dx, dy = points[..., 0] - ex, points[..., 1] - ey
            ahead = dx * c + dy * s
            right = -dx * s + dy * c
            return np.stack([SIZE / 2 + right * PPM, SIZE - EGO_ROW - ahead * PPM], -1).round().astype(np.int32)

        if len(route) > 1:
            cv2.polylines(view[2], [to_view(route)], False, 255, int(2 * PPM))
        for layer, boxes in zip((3, 4, 5), cars):
            if boxes:
                cv2.fillPoly(view[layer], list(to_view(np.array(boxes))), 255)
        for corners, state in lights:
            cv2.fillPoly(view[6 + state], [to_view(corners)], 255)
        return view


def box_corners(transform, extent):
    """The 4 corners (world x, y) of a car seen from above."""
    yaw = math.radians(transform.rotation.yaw)
    fx, fy = math.cos(yaw), math.sin(yaw)
    x, y = transform.location.x, transform.location.y
    out = []
    for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        out.append([x + fx * extent.x * a - fy * extent.y * b, y + fy * extent.x * a + fx * extent.y * b])
    return np.array(out)


def picture(view, scale=4):
    """A colored picture of the view, for watching. Not used for training."""
    out = np.zeros((SIZE, SIZE, 3), np.uint8)
    out[view[0] > 0] = (60, 60, 60)
    out[view[2] > 0] = (140, 90, 30)
    out[view[1] > 0] = (200, 200, 200)
    out[view[5] > 0] = (0, 70, 110)
    out[view[4] > 0] = (0, 120, 180)
    out[view[3] > 0] = (0, 200, 255)
    out[view[8] > 0] = (0, 200, 0)
    out[view[7] > 0] = (0, 220, 220)
    out[view[6] > 0] = (0, 0, 255)
    car = np.array([[SIZE / 2 - 4, SIZE - EGO_ROW - 9], [SIZE / 2 + 4, SIZE - EGO_ROW + 9]], np.int32)
    cv2.rectangle(out, tuple(car[0]), tuple(car[1]), (255, 255, 255), -1)
    return cv2.resize(out, (SIZE * scale, SIZE * scale), interpolation=cv2.INTER_NEAREST)