"""The car's 4 cameras, shared by the cockpit and the exam. Must match coach/coach_record.py, which makes the training data."""
import carla
import numpy as np

WIDTH, HEIGHT = 800, 480
MOUNTS = {           # location, yaw, pitch, fov; together they cover 360 degrees
    "left": (carla.Location(x=0.4, y=-1.1, z=1.3), -80, -5, 100),
    "right": (carla.Location(x=0.4, y=1.1, z=1.3), 80, -5, 100),
    "back": (carla.Location(x=-2.2, z=1.4), 180, -5, 100),
    "front": (carla.Location(x=1.5, z=1.6), 0, 0, 90),     # last, so the others are ready when the recorder saves on it
}

def attach(world, car, see, tick=0.0):
    """Spawn the cameras on the car. `see(name, image)` gets every image."""
    eyes = []
    for name, (place, yaw, pitch, fov) in MOUNTS.items():
        kind = world.get_blueprint_library().find("sensor.camera.rgb")
        kind.set_attribute("image_size_x", str(WIDTH))
        kind.set_attribute("image_size_y", str(HEIGHT))
        kind.set_attribute("fov", str(fov))
        kind.set_attribute("sensor_tick", str(tick))
        kind.set_attribute("motion_blur_intensity", "0")
        eye = world.spawn_actor(kind, carla.Transform(place, carla.Rotation(yaw=yaw, pitch=pitch)), attach_to=car)
        eye.listen(lambda image, name=name: see(name, image))
        eyes.append(eye)
    return eyes

def to_rgb(image):
    raw = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    return raw[:, :, 2::-1].copy()