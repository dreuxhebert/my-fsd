"""Watch the trained coach drive in a rendering CARLA (chase camera + its top-down view), optionally recording video.

python -m coach.coach_watch                   models/coach_best.pt in Town03
python -m coach.coach_watch --town Town05     in the held-out exam town
  --latest  use models/coach.pt    --record  save an mp4 to videos/    --fast  don't pace to real time
Needs a normal (not -nullrhi) CARLA running on port 2000.
"""
import math
import sys
import time
from collections import Counter
import carla
import cv2
import numpy as np
import torch
from coach.coach_env import CoachEnv
from coach.coach_model import Coach, to_controls
from coach.coach_view import picture
from paths import MODELS, ROOT

WIDTH, HEIGHT = 1280, 720
TICK = 0.05            # 20 fps video; the coach still acts every 0.1 s as in training (action held 2 frames)


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


class WatchEnv(CoachEnv):
    """CoachEnv with rendering on and a 0.05 s tick."""
    def settings(self, sync):
        s = self.world.get_settings()
        s.synchronous_mode = sync
        s.fixed_delta_seconds = TICK if sync else None
        s.no_rendering_mode = False
        self.world.apply_settings(s)


class TwoFrames:
    """World proxy: each env tick advances 2 frames and calls `after` on each, keeping the 0.1 s control step."""
    def __init__(self, world, after):
        self.world = world
        self.after = after

    def tick(self):
        for _ in range(2):
            frame = self.world.tick()
            self.after(frame)
        return frame

    def __getattr__(self, name):
        return getattr(self.world, name)


def main():
    town = arg("--town", "Town03")
    record = "--record" in sys.argv
    fast = "--fast" in sys.argv
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------- needs a rendering CARLA (headless training servers send no images) ----------
    client = carla.Client("localhost", 2000)
    client.set_timeout(5.0)
    try:
        client.get_server_version()
    except RuntimeError:
        sys.exit("No CARLA on port 2000. Start the normal one first (Windows + R: "
                 r"C:\CARLA\CarlaUE4.exe -windowed -ResX=320 -ResY=180), then run this again.")

    # ---------- model ----------
    coach = Coach().to(device).eval()
    if "--latest" in sys.argv:
        coach.load_state_dict(torch.load(MODELS / "coach.pt", map_location=device)["coach"])
        which = "coach.pt (latest)"
    else:
        coach.load_state_dict(torch.load(MODELS / "coach_best.pt", map_location=device))
        which = "coach_best.pt"
    print(f"loaded models/{which}")

    print(f"setting up {town}, this can take up to a minute...")
    env = WatchEnv(2000, 8000, town, seed=int(time.time()))
    library = env.world.get_blueprint_library()
    kind = library.find("sensor.camera.rgb")
    kind.set_attribute("image_size_x", str(WIDTH))
    kind.set_attribute("image_size_y", str(HEIGHT))
    kind.set_attribute("fov", "90")
    chase = env.world.spawn_actor(kind, carla.Transform(carla.Location(x=-6.5, z=2.8), carla.Rotation(pitch=-12)),
                                  attach_to=env.car)
    pictures = {}
    chase.listen(lambda image: pictures.__setitem__(image.frame, image))

    video = None
    if record:
        folder = ROOT / "videos"
        folder.mkdir(exist_ok=True)
        path = folder / f"coach_{town}_{time.strftime('%m%d_%H%M%S')}.mp4"
        video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), int(1 / TICK), (WIDTH, HEIGHT))
        print("recording to", path)

    state = {"view": None, "episode": 1, "score": 0.0, "quit": False, "last": time.time()}
    label = f"{town}  (never trained here)" if town == "Town05" else town

    def draw(frame):
        """Per frame: composite chase view, top-down view and HUD; display and optionally record."""
        began = time.time()
        while frame not in pictures and time.time() - began < 2:
            time.sleep(0.001)
        image = pictures.pop(frame, None)
        for old in [k for k in pictures if k < frame]:
            del pictures[old]
        if image is None:
            state["missing"] = state.get("missing", 0) + 1
            if state["missing"] == 3:
                print("CARLA isn't sending any pictures. Is this a no-graphics CARLA left over from coach training?\n"
                      "Close every CarlaUE4 in Task Manager, start the normal one, and run this again.")
                state["quit"] = True
            return
        state["missing"] = 0
        screen = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3].copy()
        if state["view"] is not None:
            top = picture(state["view"], scale=3)                  # 384 x 384
            screen[16:16 + top.shape[0], WIDTH - top.shape[1] - 16:WIDTH - 16] = top
            cv2.rectangle(screen, (WIDTH - top.shape[1] - 17, 15), (WIDTH - 15, 17 + top.shape[0]), (255, 255, 255), 2)
            cv2.putText(screen, "what the coach sees", (WIDTH - top.shape[1] - 10, 30 + top.shape[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        v = env.car.get_velocity()
        mph = math.hypot(v.x, v.y) * 2.237
        for i, text in enumerate([f"RL coach driving: {label}", f"{mph:.0f} mph",
                                  f"episode {state['episode']}   score {state['score']:.0f}"]):
            cv2.putText(screen, text, (20, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(screen, text, (20, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if video is not None:
            video.write(screen)
        cv2.imshow("RL coach", screen)
        if cv2.waitKey(1) == 27:                 # Esc
            state["quit"] = True
        if not fast:                             # pace to real time
            wait = TICK - (time.time() - state["last"])
            if wait > 0:
                time.sleep(wait)
        state["last"] = time.time()

    env.world = TwoFrames(env.world, draw)
    obs = env.reset()
    ends, meters = Counter(), []
    print("driving. Esc in the window to stop.\n")
    try:
        while not state["quit"]:
            state["view"] = obs[0]
            view = torch.from_numpy(obs[0][None]).to(device)
            numbers = torch.from_numpy(obs[1][None]).to(device)
            with torch.no_grad():
                ab, _ = coach(view, numbers)
            best_guess = ab[..., 0] / (ab[..., 0] + ab[..., 1])     # Beta mean: deterministic, no exploration noise
            obs, reward, done, info = env.step(to_controls(best_guess)[0].cpu().numpy())
            state["score"] += reward
            if done:
                ends[info["end"]] += 1
                meters.append(info["meters"])
                print(f"episode {state['episode']}: {info['end']} after {info['meters']:.0f} m, score {state['score']:.0f}")
                state["episode"] += 1
                state["score"] = 0.0
                obs = env.reset()
    except KeyboardInterrupt:
        pass
    finally:
        if meters:
            print(f"\n{town}: {len(meters)} episodes, {np.mean(meters):.0f} m on average before ending")
            print("ended by: " + ", ".join(f"{k} {n}" for k, n in ends.most_common()))
        chase.stop()
        chase.destroy()
        env.world = env.world.world
        env.close()
        if video is not None:
            video.release()
            print("video saved")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()