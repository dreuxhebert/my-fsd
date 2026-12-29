"""Offline checks that do not need a GPU or a running jaywalk world.

python -m tests.test_offline
"""
import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAYWALK", "/tmp/jaywalk-src")

from car.cameras import CAMERAS, MAIN, NAMES
from car.settings import DEFAULTS, Settings
from car.trails import TURNS, Air, Trails, Way
from driver.expert import AHEAD, lane_points, route_left
from driver.labels import car_gap, command_of, light_gap, teacher_plan
from driver.model import CAMERAS as MODEL_CAMERAS, VIEWS, Brain, views
from driver.train import coach_drives, load, where_at
from paths import CARLA_BRAIN, DATA, MODELS, RULES


def straight(n=40):
    return [(float(i), 0.0) for i in range(1, n + 1)]


def left_turn():
    pts = [(float(i), 0.0) for i in range(1, 12)]
    for i in range(1, 25):
        pts.append((11.0, -float(i)))
    return pts


def right_turn():
    pts = [(float(i), 0.0) for i in range(1, 12)]
    for i in range(1, 25):
        pts.append((11.0, float(i)))
    return pts


class Offline(unittest.TestCase):
    def test_folders_stay_apart_from_carla(self):
        self.assertEqual(DATA, ROOT / "data" / "jaywalk")
        self.assertEqual(MODELS, ROOT / "models" / "jaywalk")
        self.assertEqual(RULES, DATA / "rules")
        self.assertEqual(CARLA_BRAIN, ROOT / "models" / "brain.pt")

    def test_cameras_match_model_names(self):
        self.assertEqual(NAMES, MODEL_CAMERAS)
        self.assertEqual(NAMES, ["main", "wide", "pillar_left", "pillar_right",
                                 "repeater_left", "repeater_right", "rear"])
        self.assertEqual(VIEWS, 8)
        self.assertTrue(all(c["lens"] == "pinhole" for c in CAMERAS))
        self.assertEqual(CAMERAS[0]["fov"], 50)
        self.assertEqual(CAMERAS[1]["fov"], 120)
        self.assertEqual(CAMERAS[2]["yaw"], -55)
        self.assertEqual(CAMERAS[4]["yaw"], -140)
        self.assertEqual(CAMERAS[6]["name"], "rear")
        self.assertEqual(CAMERAS[0]["size"], [800, 480])
        self.assertEqual(CAMERAS[3]["size"], [640, 384])

    def test_command_from_route(self):
        self.assertEqual(command_of(straight()), 0)
        self.assertEqual(command_of(left_turn()), 1)
        self.assertEqual(command_of(right_turn()), 2)

    def test_lane_labels_follow_the_route(self):
        lane = lane_points(straight(60), AHEAD)
        self.assertEqual(lane.shape, (8, 2))
        np.testing.assert_allclose(lane[:, 0], AHEAD, atol=0.2)
        np.testing.assert_allclose(lane[:, 1], 0.0, atol=0.05)
        self.assertGreater(route_left(straight(60)), 30)

    def test_gaps(self):
        # the names jaywalk really uses
        for kind in ("car", "taxi", "bus", "truck", "van", "emergency", "parked", "person", "cyclist"):
            objects = [{"kind": kind, "x": 18.0, "y": 0.2, "length": 4.5, "width": 1.9}]
            self.assertTrue(8 < car_gap(straight(), objects) < 18, kind)
        beside = [{"kind": "parked", "x": 18.0, "y": 2.9, "length": 4.5, "width": 1.9}]
        self.assertEqual(car_gap(straight(), beside), 999)
        self.assertEqual(car_gap(straight(), []), 999)
        self.assertEqual(light_gap({"colour": "red", "distance": 12.5}), 12.5)
        self.assertEqual(light_gap({"colour": "green", "distance": 12.5}), 999)
        self.assertEqual(light_gap(None), 999)

    def test_teacher_plan_stops_and_goes(self):
        stopped = teacher_plan(0.0, 0.0)
        self.assertEqual(stopped, [0.0, 0.0, 0.0, 0.0])
        going = teacher_plan(8.0, 8.0)
        self.assertAlmostEqual(going[0], 4.0, delta=0.3)
        self.assertAlmostEqual(going[3], 16.0, delta=0.6)

    def test_views_from_tesla_rig(self):
        pictures = {}
        for camera in CAMERAS:
            w, h = camera["size"]
            pictures[camera["name"]] = np.zeros((h, w, 3), np.uint8)
        pictures[MAIN][:] = 40
        stacked = views(pictures)
        self.assertEqual(stacked.shape, (VIEWS, 3, 200, 400))

    def test_training_loader_on_synthetic_rules_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            session = folder / "nyc_test"
            session.mkdir()
            pictures = {}
            for i, camera in enumerate(CAMERAS):
                w, h = camera["size"]
                pictures[camera["name"]] = np.full((h, w, 3), 30 + i * 20, np.uint8)
            for name, picture in pictures.items():
                cv2.imwrite(str(session / f"10_{name}.jpg"), picture[:, :, ::-1])
            csv_path = folder / "data.csv"
            lane = lane_points(straight(60), AHEAD).ravel()
            with open(csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame", "town", "speed", "command", "car_gap", "light_gap", "x", "y", "yaw", "route_left"]
                           + [f"d{i}" for i in range(4)] + [f"p{i}" for i in range(16)])
                w.writerow(["nyc_test/10", "nyc", 8.0, 0, 20.0, 999.0, 1.0, 2.0, 90.0, 40.0,
                            4.0, 8.0, 12.0, 16.0] + [round(float(v), 3) for v in lane])

            import driver.train as train
            old = train.RULES
            train.RULES = folder
            try:
                rows = train.coach_drives()
            finally:
                train.RULES = old
            self.assertEqual(len(rows), 1)
            name, speed, command, path, who, block, gaps = rows[0]
            self.assertEqual(speed, 8.0)
            self.assertEqual(command, 0)
            self.assertEqual(who, "coach")
            self.assertEqual(path.shape, (4, 2))
            np.testing.assert_allclose(path[:, 0], [4.0, 8.0, 12.0, 16.0], atol=0.3)
            loaded = load(str(session / "10"))
            self.assertEqual(loaded.shape, (VIEWS, 3, 200, 400))

    def test_backbone_loads_from_old_checkpoint(self):
        old = Brain(ready_made=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.pt"
            torch_save = __import__("torch").save
            torch_save(old.state_dict(), path)
            fresh = Brain(ready_made=False)
            n = fresh.load_backbone(path)
            self.assertGreater(n, 10)
            for key, value in old.state_dict().items():
                if key.startswith("eyes."):
                    self.assertTrue((fresh.state_dict()[key] == value).all())

    def test_where_at_matches_distance(self):
        lane = lane_points(straight(60), AHEAD)
        path = where_at(lane, [4.0, 8.0, 12.0, 16.0])
        np.testing.assert_allclose(path[:, 0], [4.0, 8.0, 12.0, 16.0], atol=0.3)


class Blank:
    """Stands in for the screen's painter."""
    def __init__(self):
        self.parts = []

    def ribbon(self, points, *rest):
        self.parts.append(np.zeros((6, 9)))

    shadow = ribbon


class Screen(unittest.TestCase):
    def test_finds_turns(self):
        self.assertIsNone(Way(straight(60)).turn())
        start, end, angle = Way(left_turn()).turn()
        self.assertTrue(3 < start < 11 < end < 20)
        self.assertLess(angle, -1.2)
        self.assertGreater(Way(right_turn()).turn()[2], 1.2)

    def test_trails_draw(self):
        for kind in ("line", "lights", "arches"):
            flat, air = Blank(), Air(np.array([0, 5.3, 10.8]), (0.6, 0.3, 1.0))
            trails = Trails(1)
            trails.tick(0.0, 8.0)
            trails.trail(kind, flat, air, straight(60), 8.0, 1e9)
            self.assertTrue(flat.parts, kind)
            self.assertTrue(np.isfinite(air.corners()).all())
        # nothing to show: no route, or already stopped at a red light
        for points, stop in (([], 1e9), (straight(1), 1e9), (straight(60), 1.0)):
            flat, air = Blank(), Air(np.array([0, 5.3, 10.8]), (0.6, 0.3, 1.0))
            for kind in ("line", "lights", "arches"):
                Trails(1).trail(kind, flat, air, points, 0.0, stop)
            self.assertFalse(flat.parts)

    def test_turns_change(self):
        """Every turn gets an effect, never the same twice in a row, and it goes away after the turn."""
        trails, seen, time = Trails(3), [], 0.0
        for n in range(12):
            for route in (left_turn(), right_turn(), left_turn()):
                time += 0.4
                trails.tick(time, 8.0)
                air = Air(np.array([0, 5.3, 10.8]), (0.6, 0.3, 1.0))
                trails.turn(Blank(), air, route)
                self.assertTrue(np.isfinite(air.corners()).all())
            seen.append(trails.effect)
            trails.turn(Blank(), air, straight(60))
            self.assertIsNone(trails.effect)
        self.assertEqual(set(seen), set(TURNS))
        self.assertTrue(all(a != b for a, b in zip(seen, seen[1:])))
        trails.turn(Blank(), air, [])

    def test_settings_are_remembered(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "s.json"
            Settings(file).change(trail="arches", hue=0.3)
            self.assertEqual((Settings(file).trail, Settings(file).hue), ("arches", 0.3))
            for broken in ("{", "[]", '{"trail": "x", "hue": null, "paint": 3}', '{"paint": []}'):
                file.write_text(broken)
                self.assertEqual(Settings(file).values["trail"], DEFAULTS["trail"])


if __name__ == "__main__":
    unittest.main()
