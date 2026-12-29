"""Watch it drive, from the driver's seat or from behind the car.

python -m car.watch                       your network, or the coach (jaywalk's Rules) until there is one
python -m car.watch --driver rules        the coach
python -m car.watch --city sf --start "Valencia Street"
python -m car.watch --fast                as fast as it goes instead of real time

V: driver's seat or behind the car    S: settings on the car's screen    N: next drive    Esc: quit
In the settings: click and drag with the mouse, or use the arrow keys. S or Esc closes them. The car keeps driving.
When a drive ends, the next one starts by itself.
"""
import random
import sys
import time
import numpy as np
import pygame
from car.cabin import EYES, HIGH, WIDE, Cabin
from car.cameras import CAMERAS
from car.screen import Screen
from car.sim import HZ, make_scene, open_world, random_drive, rules_view
from driver.labels import car_gap, command_of
from paths import MODELS, use_jaywalk

BEHIND = {"name": "behind", "forward": -6.3, "right": 0.0, "up": 2.35, "yaw": 0, "pitch": -9, "fov": 70,
          "size": [WIDE, HIGH], "lens": "pinhole"}
VIEWS = [EYES, BEHIND]
COMMANDS = ["", "Turn left", "Turn right", "Go straight"]
FULL_LOCK = 0.62         # rad, jaywalk's front wheels
CARD = (494, 299)        # the screen in the corner, seen from behind


def rounded(size, radius=18):
    mask = pygame.Surface(size, pygame.SRCALPHA)
    pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, *size), border_radius=radius)
    return mask


class Quit(KeyboardInterrupt):
    """Esc or the window was closed. The exam stops on it too."""


class Watch:
    """The window. show() draws one moment; `next` is set when N was pressed."""

    def __init__(self):
        pygame.init()
        self.window = pygame.display.set_mode((WIDE, HIGH))
        pygame.display.set_caption("My FSD")
        self.cabin = Cabin()                             # before the screen: drawing it takes over the graphics card
        self.screen, self.mask = Screen((1140, 690)), rounded(CARD)
        self.first_person = True
        self.settings, self.lean, self.drawn = False, 0.0, time.perf_counter()
        self.next = False
        self.clock = pygame.time.Clock()

    def keys(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise Quit
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if not self.settings:
                        raise Quit
                    self.settings = False
                if event.key == pygame.K_s:
                    self.settings = not self.settings
                    self.first_person = True
                if self.settings:
                    self.screen.menu.key(event.key)
                if event.key == pygame.K_v:
                    self.first_person, self.settings, self.lean = not self.first_person, False, 0.0
                if event.key == pygame.K_n:
                    self.next = True
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.settings:
                self.screen.menu.press(self.cabin.on_screen(event.pos))
            if event.type == pygame.MOUSEMOTION and self.settings:
                self.screen.menu.drag(self.cabin.on_screen(event.pos))
            if event.type == pygame.MOUSEBUTTONUP:
                self.screen.menu.release()
        # leaning over to the screen and back takes about 0.8 s
        now = time.perf_counter()
        step = min(0.1, now - self.drawn) / 0.8
        self.drawn = now
        self.lean = min(1.0, self.lean + step) if self.settings else max(0.0, self.lean - step)

    def show(self, state, pilot=None, plan=None, braking=False, fps=None):
        """pilot: the network's Pilot, or None when the coach drives. plan: the network's own path."""
        self.keys()
        lean = self.lean * self.lean * (3 - 2 * self.lean)          # starts and stops softly
        sees = []
        if pilot is not None and pilot.car is not None:
            sees.append(f"Sees car: {pilot.car * 3.28:.0f} ft")
        if pilot is not None and pilot.red is not None:
            sees.append(f"Sees red light: {pilot.red * 3.28:.0f} ft")
        lead = None
        if car_gap(state.route, state.objects) < 40:
            ahead = [(o["x"], n) for n, o in enumerate(state.objects) if o["x"] > 0 and abs(o["y"]) < 1.8]
            lead = min(ahead)[1] if ahead else None
        panel = self.screen.draw(state, plan, "FSD" if pilot is not None else "Coach", COMMANDS[command_of(state.route)],
                                 braking, lead, sees, max(0.0, lean * 2 - 1))

        view = EYES if self.first_person else BEHIND
        picture = np.array(state.images[view["name"]], copy=True)
        if self.first_person:
            self.cabin.draw(picture, panel, state.steering_angle / FULL_LOCK, lean, self.screen.settings.color)
        self.window.blit(pygame.image.frombuffer(picture.tobytes(), (WIDE, HIGH), "RGB"), (0, 0))
        if not self.first_person:
            card = pygame.transform.smoothscale(panel, CARD).convert_alpha()
            card.blit(self.mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
            self.window.blit(card, (WIDE - CARD[0] - 20, HIGH - CARD[1] - 20))
        self.on_top()
        pygame.display.flip()
        if fps:
            self.clock.tick(fps)

    def on_top(self):
        """For voice.drive, which writes what I said over the picture."""

    def close(self):
        self.screen.ctx.release()
        pygame.quit()


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def watch_drive(scene, window, network, teacher):
    """One drive. The network sees its own cameras only; the two views are just for the window."""
    with open_world(scene, cameras=(CAMERAS if network else []) + VIEWS) as world:
        about = type("info", (), {"vehicle": world.vehicle, "cameras": {}, "hz": HZ})()
        (network or teacher).reset(about)
        count, control, window.next = 0, None, False
        while not world.done and not window.next:
            state = world.state
            if network is None:
                control = teacher.act(rules_view(state))
            elif count % round(HZ / network.hz) == 0:
                control = network.act(state)
            window.show(state, network and network.pilot, network and network.plan, control.brake > 0.05,
                        None if "--fast" in sys.argv else HZ)
            world.tick(control)
            count += 1
        return world.score


def main():
    who = arg("--driver", "network" if (MODELS / "brain.pt").exists() else "rules")
    use_jaywalk()
    from jaywalk.agents import Rules
    network = None
    if who == "network":
        from driver.agent import Driver
        network = Driver()
        network.setup()
    print("driving:", "my network" if network else "the coach (jaywalk's Rules)")
    city, start = arg("--city", None), arg("--start", None)
    picker, window = random.Random(), Watch()
    try:
        while True:
            scene = (make_scene(name=start, city=city or "nyc", start=start, metres=500, seed=picker.randrange(1, 10_000))
                     if start else random_drive(picker, city))
            print(f"{scene.name}  {scene.metres:.0f} m  loading...")
            try:
                score = watch_drive(scene, window, network, Rules())
                print(f"  score {score['score']} ({score['end']})" if score else "  skipped")
            except RuntimeError as problem:
                if start:
                    raise
                print("  problem with jaywalk:", problem, "- picking another drive")
    except (Quit, KeyboardInterrupt):
        print("stopped")
    finally:
        window.close()


if __name__ == "__main__":
    main()
