"""Records 4 cameras plus controls and pose to data/drives/ (one folder per session, rows in data.csv).
Used by car.cockpit.
"""
import csv
import os
import threading
import time
import cv2
import numpy as np
from paths import DRIVES

FOLDER = DRIVES
CAMERAS = ["front", "left", "right", "back"]
COLUMNS = ["frame", "steer", "gas", "brake", "speed", "command", "car_gap", "light_gap",
           "x", "y", "yaw", "time"]

class Recorder:
    """Saves camera frames and driving state.

    Rows are held 5 s before being written, so a crash or missed turn can discard
    the lead-up before it reaches the training data.
    """

    def __init__(self):
        os.makedirs(FOLDER, exist_ok=True)
        self.path = os.path.join(FOLDER, "data.csv")
        self.saved = 0
        if os.path.exists(self.path):
            with open(self.path) as f:
                old = f.readline().strip().split(",") != COLUMNS
            if old:
                os.replace(self.path, os.path.join(FOLDER, time.strftime("old_%H%M%S.csv")))
                print("data/drives/data.csv was from an older version, so I renamed it and started a new one")
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.saved = max(sum(1 for _ in f) - 1, 0)
        self.file = open(self.path, "a", newline="")
        self.writer = csv.writer(self.file)
        if self.file.tell() == 0:
            self.writer.writerow(COLUMNS)
        self.on = False
        self.now = None
        self.session = ""
        self.waiting = []
        self.latest = {}
        self.still = 0
        self.lock = threading.Lock()

    def start(self, takeover=False):
        self.session = ("takeover_" if takeover else "") + time.strftime("%m%d_%H%M%S")
        os.makedirs(os.path.join(FOLDER, self.session), exist_ok=True)
        self.still = 0
        self.latest = {}
        self.on = True

    def stop(self):
        self.on = False
        self.now = None
        self.write(wait=0)

    def camera(self, name):
        """CARLA sensor callback for one camera."""
        def see(image):
            if not self.on or self.now is None:
                return
            raw = np.frombuffer(image.raw_data, dtype=np.uint8)
            self.latest[name] = raw.reshape(image.height, image.width, 4)[:, :, :3].copy()
            if name == "front":
                self.save(image.frame, image.timestamp)
        return see

    def save(self, frame, when):
        """Save one frame per camera plus one data row; only 1 in 5 frames while stationary."""
        now = self.now
        if now is None or len(self.latest) < len(CAMERAS):
            return
        if now[3] < 0.3:
            self.still += 1
            if self.still % 5:
                return
        name = f"{self.session}/{frame}"
        for camera in CAMERAS:
            cv2.imwrite(os.path.join(FOLDER, f"{name}_{camera}.jpg"), self.latest[camera], [cv2.IMWRITE_JPEG_QUALITY, 92])
        with self.lock:
            self.waiting.append((time.time(), [name] + [round(float(v), 4) for v in now] + [round(when, 3)]))

    def throw_away(self):
        with self.lock:
            lost = len(self.waiting)
            self.waiting = []
        return lost

    def write(self, wait=5):
        with self.lock:
            ready = [row for when, row in self.waiting if time.time() - when >= wait]
            self.waiting = self.waiting[len(ready):]
        self.writer.writerows(ready)
        self.saved += len(ready)
        if ready:
            self.file.flush()

    def close(self):
        self.stop()
        self.file.close()