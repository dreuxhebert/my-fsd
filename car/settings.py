"""What can be changed on the car's screen, and the menu to do it. Saved in screen_settings.json.

S opens the menu. Mouse: click and drag. Keys: up/down picks a row, left/right changes it.
"""
import colorsys
import json
import math
import pygame
from paths import ROOT

FILE = ROOT / "screen_settings.json"
TRAILS = [("line", "Line"), ("lights", "Lights"), ("arches", "Arches")]
# name: (hue, how strong), both 0 to 1
COLORS = {"purple": (0.745, 0.64), "blue": (0.600, 0.80), "cyan": (0.510, 0.78), "green": (0.390, 0.75), "yellow": (0.135, 0.80),
          "orange": (0.065, 0.85), "red": (0.990, 0.80), "pink": (0.900, 0.58), "white": (0.745, 0.0)}
PAINTS = {"silver": (0.62, 0.63, 0.66), "white": (0.88, 0.89, 0.91), "gray": (0.17, 0.18, 0.20), "black": (0.030, 0.031, 0.036),
          "blue": (0.02, 0.08, 0.32), "red": (0.42, 0.015, 0.025)}
DEFAULTS = {"trail": "lights", "hue": COLORS["purple"][0], "strong": COLORS["purple"][1], "paint": "silver"}
ROWS = ["trail", "color", "hue", "strong", "paint"]


class Settings:
    def __init__(self, file=FILE):
        self.file = file
        self.values = dict(DEFAULTS)
        try:
            saved = json.loads(file.read_text(encoding="utf-8"))
            if saved.get("trail") in dict(TRAILS):
                self.values["trail"] = saved["trail"]
            if saved.get("paint") in PAINTS:
                self.values["paint"] = saved["paint"]
            for name in ("hue", "strong"):
                self.values[name] = min(1.0, max(0.0, float(saved.get(name, DEFAULTS[name]))))
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    def __getattr__(self, name):
        try:
            return self.__dict__["values"][name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def color(self):
        """The trail's color, RGB 0 to 1."""
        return colorsys.hsv_to_rgb(self.hue % 1.0, self.strong, 1.0)

    def change(self, **new):
        self.values.update(new)
        try:
            self.file.write_text(json.dumps(self.values, indent=1), encoding="utf-8")
        except OSError:
            pass                                 # it still works, it just won't be remembered

    def reset(self):
        self.change(**DEFAULTS)


class Menu:
    """The settings card on the left of the screen. Positions are for a 760 x 460 screen and scaled by `unit`."""

    def __init__(self, settings, unit):
        self.settings, self.unit, self.row, self.dragging = settings, unit, 0, None
        font = lambda size, bold=False: pygame.font.SysFont("segoeui,dejavusans", max(9, round(size * unit)), bold=bold)
        self.title, self.label, self.small = font(27, True), font(13, True), font(15)
        self.bar = None

    def box(self, x, y, w, h):
        return pygame.Rect(*(round(v * self.unit) for v in (x, y, w, h)))

    # ---------- where things are ----------
    def tile(self, n):
        return self.box(28 + n * 106, 92, 98, 78)

    def dot(self, n, y, gap):
        return self.box(28 + n * gap, y, 25, 25)

    def slider(self, name):
        return self.box(28, 251 if name == "hue" else 278, 310, 13)

    # ---------- input ----------
    def press(self, spot):
        """spot: in the screen's own pixels."""
        for n, (name, _) in enumerate(TRAILS):
            if self.tile(n).collidepoint(spot):
                self.row = 0
                return self.settings.change(trail=name)
        for n, name in enumerate(COLORS):
            if self.dot(n, 212, 35.6).inflate(6, 6).collidepoint(spot):
                self.row = 1
                return self.settings.change(hue=COLORS[name][0], strong=COLORS[name][1])
        for name in ("hue", "strong"):
            if self.slider(name).inflate(16, 16).collidepoint(spot):
                self.row, self.dragging = ROWS.index(name), name
                return self.drag(spot)
        for n, name in enumerate(PAINTS):
            if self.dot(n, 334, 44).inflate(8, 8).collidepoint(spot):
                self.row = 4
                return self.settings.change(paint=name)
        if self.box(28, 392, 92, 32).collidepoint(spot):
            self.settings.reset()

    def drag(self, spot):
        if self.dragging:
            bar = self.slider(self.dragging)
            self.settings.change(**{self.dragging: float(min(1.0, max(0.0, (spot[0] - bar.x) / bar.w)))})

    def release(self):
        self.dragging = None

    def key(self, key):
        s, step = self.settings, {pygame.K_LEFT: -1, pygame.K_RIGHT: 1}.get(key, 0)
        if key in (pygame.K_UP, pygame.K_DOWN):
            self.row = (self.row + (1 if key == pygame.K_DOWN else -1)) % len(ROWS)
        elif step:
            row = ROWS[self.row]
            if row == "trail":
                names = [name for name, _ in TRAILS]
                s.change(trail=names[(names.index(s.trail) + step) % len(names)])
            elif row == "color":
                names = list(COLORS)
                now = min(range(len(names)), key=lambda n: self.apart(COLORS[names[n]]))
                pick = COLORS[names[(now + step) % len(names)]]
                s.change(hue=pick[0], strong=pick[1])
            elif row == "hue":
                s.change(hue=(s.hue + step * 0.02) % 1.0)
            elif row == "strong":
                s.change(strong=min(1.0, max(0.0, s.strong + step * 0.05)))
            else:
                names = list(PAINTS)
                s.change(paint=names[(names.index(s.paint) + step) % len(names)])

    def apart(self, color):
        turn = abs(color[0] - self.settings.hue)
        return min(turn, 1 - turn) * min(color[1], self.settings.strong) * 3 + abs(color[1] - self.settings.strong)

    # ---------- drawing ----------
    def draw(self, panel, shown):
        """shown: 0 to 1, how far the menu has faded in."""
        u, s = self.unit, self.settings
        paint = tuple(round(255 * v) for v in s.color)
        sheet = pygame.Surface(panel.get_size(), pygame.SRCALPHA)
        card = self.box(12, 12, 344, 436)
        pygame.draw.rect(sheet, (22, 24, 30, 236), card, border_radius=round(18 * u))
        pygame.draw.rect(sheet, (70, 75, 88, 160), card, max(1, round(u)), border_radius=round(18 * u))
        text = lambda font, words, x, y, tint: sheet.blit(font.render(words, True, tint), self.box(x, y, 0, 0).topleft)
        text(self.title, "Settings", 28, 22, (244, 246, 250))
        for row, words, y in ((0, "TRAIL", 68), (1, "TRAIL COLOR", 188), (4, "CAR COLOR", 310)):
            near = self.row == row or row == 1 and self.row in (2, 3)
            text(self.label, words, 28, y, paint if near else (140, 147, 162))

        for n, (name, words) in enumerate(TRAILS):
            box, on = self.tile(n), s.trail == name
            pygame.draw.rect(sheet, (42, 45, 55, 255) if on else (32, 34, 42, 255), box, border_radius=round(11 * u))
            if on:
                pygame.draw.rect(sheet, paint, box, max(2, round(2.2 * u)), border_radius=round(11 * u))
            self.icon(sheet, name, box, paint if on else (128, 134, 150))
            label = self.small.render(words, True, (240, 243, 248) if on else (160, 166, 180))
            sheet.blit(label, (box.centerx - label.get_width() // 2, box.bottom - label.get_height() - round(3 * u)))

        for n, name in enumerate(COLORS):
            hue, strong = COLORS[name]
            self.swatch(sheet, self.dot(n, 212, 35.6), colorsys.hsv_to_rgb(hue, strong, 1), abs(hue - s.hue) + abs(strong - s.strong) < 0.004, self.row == 1)
        for name in ("hue", "strong"):
            self.draw_slider(sheet, name)
        for n, name in enumerate(PAINTS):
            tone = tuple(min(1, v ** 0.6 + 0.03) for v in PAINTS[name])
            self.swatch(sheet, self.dot(n, 334, 44), tone, s.paint == name, self.row == 4)

        reset = self.box(28, 392, 92, 32)
        pygame.draw.rect(sheet, (44, 47, 57, 255), reset, border_radius=round(10 * u))
        words = self.small.render("Reset", True, (226, 230, 238))
        sheet.blit(words, (reset.centerx - words.get_width() // 2, reset.centery - words.get_height() // 2))
        text(self.small, "S to close", 252, 397, (130, 137, 152))
        sheet.set_alpha(round(255 * shown))
        panel.blit(sheet, (0, 0))

    def swatch(self, sheet, box, tone, on, near):
        middle, r = box.center, box.w // 2
        if on:
            pygame.draw.circle(sheet, (246, 248, 252), middle, r + round(3.5 * self.unit), max(2, round(2 * self.unit)))
        pygame.draw.circle(sheet, tuple(round(255 * v) for v in tone), middle, r)
        pygame.draw.circle(sheet, (255, 255, 255, 60), middle, r, 1)

    def draw_slider(self, sheet, name):
        s, bar = self.settings, self.slider(name)
        strip = pygame.Surface((64, 1))
        for x in range(64):
            v = x / 63
            tone = colorsys.hsv_to_rgb(v % 1.0, 0.75, 1) if name == "hue" else colorsys.hsv_to_rgb(s.hue % 1.0, v, 1)
            strip.set_at((x, 0), tuple(round(255 * c) for c in tone))
        strip = pygame.transform.smoothscale(strip, bar.size).convert_alpha() if pygame.display.get_surface() else pygame.transform.scale(strip, bar.size)
        mask = pygame.Surface(bar.size, pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, *bar.size), border_radius=bar.h // 2)
        mask.blit(strip, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        sheet.blit(mask, bar.topleft)
        value = s.hue % 1.0 if name == "hue" else s.strong
        knob = (round(bar.x + value * bar.w), bar.centery)
        r = round((10 if ROWS[self.row] == name else 8.5) * self.unit)
        pygame.draw.circle(sheet, (250, 251, 253), knob, r)
        pygame.draw.circle(sheet, (20, 22, 28), knob, r, max(1, round(self.unit)))

    def icon(self, sheet, name, box, tone):
        """A tiny road seen from behind the car."""
        u, x, top, low = self.unit, box.centerx, box.y + 10 * self.unit, box.y + 50 * self.unit
        spread = lambda k: 15 * u * (0.25 + 0.75 * k)
        if name == "line":
            pygame.draw.polygon(sheet, tone, [(x - spread(1) * 0.62, low), (x + spread(1) * 0.62, low), (x + spread(0) * 0.62, top), (x - spread(0) * 0.62, top)])
        elif name == "lights":
            for k in (0.05, 0.33, 0.64, 1.0):
                for side in (-1, 1):
                    r = max(1, round((1.2 + 2.4 * k) * u))
                    pygame.draw.circle(sheet, tone, (round(x + side * spread(k)), round(top + (low - top) * k)), r)
        else:
            for k in (0.12, 0.5, 1.0):
                w, floor = spread(k) * 1.25, top + (low - top) * (0.35 + 0.65 * k)
                arch = [(x - w * math.copysign(abs(math.cos(t)) ** 0.5, math.cos(t)), floor - w * 1.35 * abs(math.sin(t)) ** 0.5)
                        for t in (i * math.pi / 14 for i in range(15))]
                pygame.draw.lines(sheet, tone, False, arch, max(1, round((0.8 + 1.4 * k) * u)))
