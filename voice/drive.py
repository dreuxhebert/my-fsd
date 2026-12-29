"""Talk to the car while it drives.

python -m voice.drive                      your network, or the coach until there is one
python -m voice.drive --driver rules       the coach, which can also change lanes
python -m voice.drive --start "West 14th Street"
python -m voice.drive --typing             no microphone

Hold SPACE and talk, or press ENTER, type and press ENTER again.
"turn left at the next light"   "slow down to 15"   "stop, wait until I open the garage, then go"   "never mind"
The other keys are the same as in car.watch: V view, S settings, N next drive, Esc quit. The drive has no end.

Needs `python -m setup.add_voice_route` once, so the route can change on the way.
"""
import random
import sys
import pygame
from car.cabin import HIGH, WIDE
from car.cameras import CAMERAS
from car.sim import HZ, make_scene, open_world, random_drive, rules_view
from car.watch import VIEWS, Quit, Watch, arg
from paths import MODELS, use_jaywalk
from setup.add_voice_route import FILE
from voice.commander import Commander
from voice.listen import Ears


class TalkWindow(Watch):
    """car.watch's window with a microphone key, a typing line and what the car answered."""

    def __init__(self, ears):
        super().__init__()
        self.ears, self.typed, self.said, self.commander = ears, None, "", None
        self.big, self.small = pygame.font.SysFont("segoeui,arial", 26), pygame.font.SysFont("segoeui,arial", 20)

    def keys(self):
        """Takes the keys for talking and typing; the rest goes to car.watch."""
        rest = []
        for event in pygame.event.get():
            down = event.type == pygame.KEYDOWN
            if self.typed is not None and down:
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    if self.typed.strip():
                        self.ears.type(self.typed.strip())
                    self.typed = None
                elif event.key == pygame.K_ESCAPE:
                    self.typed = None
                elif event.key == pygame.K_BACKSPACE:
                    self.typed = self.typed[:-1]
                elif event.unicode.isprintable():
                    self.typed += event.unicode
            elif down and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and not self.settings:
                self.typed = ""
            elif down and event.key == pygame.K_SPACE:
                self.ears.press()
            elif event.type == pygame.KEYUP and event.key == pygame.K_SPACE:
                self.ears.release()
            else:
                rest.append(event)
        for event in rest:
            pygame.event.post(event)
        super().keys()

    def on_top(self):
        """Top left: what I said, what the car answered, what it's doing."""
        lines = []
        if self.ears.talking:
            lines.append((self.big, "listening...", (120, 220, 255)))
        elif self.typed is not None:
            lines.append((self.big, "> " + self.typed + "_", (255, 255, 255)))
        elif self.said:
            lines.append((self.big, f'"{self.said}"', (255, 255, 255)))
        if self.commander and self.commander.reply:
            lines.append((self.small, self.commander.reply, (190, 170, 255)))
        if self.commander and self.commander.doing:
            lines.append((self.small, "now: " + self.commander.doing, (190, 190, 190)))
        if self.ears.trouble:
            lines.append((self.small, self.ears.trouble[:110], (255, 170, 120)))
        if not lines:
            return
        drawn = [font.render(text, True, colour) for font, text, colour in lines]
        box = pygame.Surface((min(WIDE - 40, max(d.get_width() for d in drawn) + 32), sum(d.get_height() + 4 for d in drawn) + 20), pygame.SRCALPHA)
        pygame.draw.rect(box, (0, 0, 0, 165), box.get_rect(), border_radius=14)
        y = 10
        for d in drawn:
            box.blit(d, (16, y))
            y += d.get_height() + 4
        self.window.blit(box, (20, 20))


def talk_drive(scene, window, network, teacher):
    with open_world(scene, cameras=(CAMERAS if network else []) + VIEWS) as world:
        about = type("info", (), {"vehicle": world.vehicle, "cameras": {}, "hz": HZ})()
        (network or teacher).reset(about)
        commander = window.commander = Commander(world, lanes=network is None)
        count, control, window.next = 0, None, False
        while not world.done and not window.next:
            state = world.state
            heard = window.ears.get()
            if heard:
                window.said = heard[0]
                print(f'  "{heard[0]}" -> {commander.hear(*heard)}')
            commander.tick(state)
            if network is None:
                driver = teacher.act(rules_view(state))
            elif count % round(HZ / network.hz) == 0:
                driver = network.act(state)
            control = type(driver)(driver.steer, driver.gas, driver.brake)      # a copy: the network's lasts two ticks
            commander.control(state, control, 1 / HZ)
            window.show(state, network and network.pilot, network and network.plan, control.brake > 0.05,
                        None if "--fast" in sys.argv else HZ)
            world.tick(control)
            count += 1
        return world.done


def main():
    if "my-fsd: begin" not in FILE.read_text(encoding="utf-8"):
        raise SystemExit("run this once first: python -m setup.add_voice_route")
    who = arg("--driver", "network" if (MODELS / "brain.pt").exists() else "rules")
    use_jaywalk()
    from jaywalk.agents import Rules
    network = None
    if who == "network":
        from driver.agent import Driver
        network = Driver()
        network.setup()
    ears = Ears(microphone="--typing" not in sys.argv)
    print("driving:", "my network" if network else "the coach (jaywalk's Rules)")
    print(ears.trouble or "hold SPACE and talk, or press ENTER and type")
    start, picker, window = arg("--start", None), random.Random(), TalkWindow(ears)
    try:
        while True:
            scene = make_scene(name=start, city="nyc", start=start, metres=500, seed=picker.randrange(1, 10_000)) if start else random_drive(picker)
            scene.time_limit = 1e9
            print(f"{scene.name}  loading...")
            try:
                print("  ended:", talk_drive(scene, window, network, Rules()) or "next")
            except RuntimeError as problem:
                if start:
                    raise
                print("  problem with jaywalk:", problem, "- picking another drive")
    except (Quit, KeyboardInterrupt):
        print("stopped")
    finally:
        window.close()
        ears.close()


if __name__ == "__main__":
    main()
