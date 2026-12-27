"""Tesla-style pinhole camera rig, shared by recording, training, the agent, the exam and the watch window.

Jaywalk places a camera with forward / right / up from the middle of the car on the ground.
Yaw is degrees to the right, pitch is degrees up. All lenses are pinhole: jaywalk's fisheye
draws several views per camera and is too expensive for seven cameras on a 16 GB card.

The real Tesla wide and rear cameras are fisheye. Here they are wide pinholes instead.
Resolutions stay modest so recording and training stay practical: main and wide at 800x480,
the other five at 640x384.
"""

# name, forward, right, up, yaw, pitch, fov, size
# Windshield pair sits high and slightly ahead of the cabin centre.
# B-pillars look forward and outward. Repeaters sit on the front fenders and look backward.
# Rear sits above the plate.
CAMERAS = [
    {"name": "main", "forward": 0.85, "right": -0.04, "up": 1.42, "yaw": 0, "pitch": -1, "fov": 50, "size": [800, 480]},
    {"name": "wide", "forward": 0.85, "right": 0.04, "up": 1.42, "yaw": 0, "pitch": -2, "fov": 120, "size": [800, 480]},
    {"name": "pillar_left", "forward": 0.35, "right": -0.92, "up": 1.18, "yaw": -55, "pitch": -4, "fov": 90, "size": [640, 384]},
    {"name": "pillar_right", "forward": 0.35, "right": 0.92, "up": 1.18, "yaw": 55, "pitch": -4, "fov": 90, "size": [640, 384]},
    {"name": "repeater_left", "forward": 1.70, "right": -0.94, "up": 0.88, "yaw": -140, "pitch": -6, "fov": 80, "size": [640, 384]},
    {"name": "repeater_right", "forward": 1.70, "right": 0.94, "up": 0.88, "yaw": 140, "pitch": -6, "fov": 80, "size": [640, 384]},
    {"name": "rear", "forward": -2.30, "right": 0.0, "up": 0.78, "yaw": 180, "pitch": -12, "fov": 120, "size": [640, 384]},
]
NAMES = [c["name"] for c in CAMERAS]
MAIN = "main"          # full-detail crop for distant lights and cars
for camera in CAMERAS:
    camera["lens"] = "pinhole"
