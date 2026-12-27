"""Watch the camera network drive, with the Tesla-style cameras and the FSD screen.

python -m car.watch
python -m car.watch --city sf --start "Valencia Street"
Esc or closing the window quits. M cycles the FSD screen layout.
"""
import sys
import numpy as np
import pygame
from car.cameras import NAMES
from car.screen import SIZES, draw_screen
from car.sim import make_scene, open_world, pictures_of, random_drive
from driver.agent import Driver
from driver.labels import car_gap, command_of
from paths import MODELS

WIDTH, HEIGHT = 1280, 900
NAMES_CMD = ["Follow road", "Turn left", "Turn right", "Go straight"]
# two rows of camera tiles, then the FSD screen
TILES = [
    ("repeater_left", 0, 0, 320, 180),
    ("pillar_left", 320, 0, 320, 180),
    ("main", 640, 0, 320, 180),
    ("wide", 960, 0, 320, 180),
    ("repeater_right", 0, 180, 320, 180),
    ("pillar_right", 320, 180, 320, 180),
    ("rear", 640, 180, 640, 180),
]


class Watch:
    def __init__(self):
        pygame.init()
        self.window = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("My FSD")
        self.font = pygame.font.SysFont("segoeui", 28)
        self.small = pygame.font.SysFont("segoeui", 20)
        self.layout = 0
        self.layouts = ["split", "car", "map"]

    def show(self, state, pictures, command, pilot, plan=None):
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                raise KeyboardInterrupt
            if event.type == pygame.KEYDOWN and event.key == pygame.K_m:
                self.layout = (self.layout + 1) % 3
        self.window.fill((12, 12, 14))
        for name, x, y, w, h in TILES:
            pic = pictures[name]
            surf = pygame.surfarray.make_surface(np.swapaxes(pic, 0, 1))
            self.window.blit(pygame.transform.smoothscale(surf, (w, h)), (x, y))
            self.window.blit(self.small.render(name, True, (230, 230, 230)), (x + 8, y + 6))
        sees = []
        if pilot is not None and pilot.car is not None:
            sees.append(f"Sees car: {pilot.car * 3.28:.0f} ft")
        if pilot is not None and pilot.red is not None:
            sees.append(f"Sees red light: {pilot.red * 3.28:.0f} ft")
        lead = None
        gap = car_gap(state.route, state.objects)
        if gap < 40:
            lead = 0
        panel = draw_screen(SIZES[self.layouts[self.layout]], state.lanes, state.objects, state.route, plan,
                            state.speed * 2.237, True, False, lead, sees, NAMES_CMD[command], self.font)
        scaled = pygame.transform.smoothscale(panel, (760, 460))
        self.window.blit(scaled, (260, 400))
        pygame.display.flip()

    def close(self):
        pygame.quit()


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    if not MODELS.joinpath("brain.pt").exists():
        raise SystemExit("no models/jaywalk/brain.pt yet. Train with python -m driver.train --fresh")
    driver = Driver()
    driver.setup()
    city = arg("--city", None)
    start = arg("--start", None)
    if start:
        scene = make_scene(name="watch", city=city or "nyc", start=start, metres=300, seed=1)
    else:
        import random
        scene = random_drive(random.Random(1), city)
    watch = Watch()
    try:
        with open_world(scene) as world:
            driver.reset(type("info", (), {"vehicle": world.vehicle, "cameras": {}, "hz": driver.hz})())
            asked, control, plan = 0, None, None
            while not world.done:
                state = world.state
                if asked % 2 == 0:
                    pictures = pictures_of(state)
                    seen = type("seen", (), {"images": state.images, "speed": state.speed, "route": state.route})()
                    control = driver.act(seen)
                    plan = None
                    watch.show(state, pictures, command_of(state.route), driver.pilot, plan)
                asked += 1
                world.tick(control)
            print(world.score)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        watch.close()


if __name__ == "__main__":
    main()
