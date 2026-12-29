"""Carries out the steps one after the other, on top of whoever drives (the coach or the network).

Turns and lane changes change the route; the driver follows it as always. Speed, stop and wait only ever hold the driver
back: red lights, cars and people are still the driver's job, and nothing here can press the gas harder than it does.
"""
from voice.plan import MPH, Step, answers

EASY = 2.5               # m/s2, how it slows down for me
SIDE = 3.2               # m, about one lane
ROUTE = 1000             # m planned ahead; avenues are 250 m apart, so the second left can be far
ANY = 99.0               # m/s: no limit from me


class Commander:
    def __init__(self, world, lanes=True):
        """lanes: whether this driver can change lanes. The network can't until it has seen it in training."""
        self.world, self.lanes = world, lanes
        self.steps, self.hold, self.cap = [], False, None
        self.started, self.mark, self.allow, self.quiet = None, 0.0, ANY, 0.0
        self.reply = ""

    # ---------- what I say ----------
    def hear(self, text, steps):
        """A new sentence. Returns what the car answers."""
        now = self.steps[0] if self.steps else None
        if now and now.do == "wait" and now.until == "me" and answers(now.words, text):
            self.finish()
            self.reply = "ok" + (f", {self.steps[0]}" if self.steps else ", going")
            return self.reply
        if not steps:
            self.reply = "didn't get that"
            return self.reply
        missing = [s.words for s in steps if s.do == "cannot"]
        if missing:                                  # not half of an order
            self.reply = "I can't " + " or ".join(dict.fromkeys(missing)) + " yet"
            return self.reply
        if any(s.do == "lane" for s in steps) and not self.lanes:
            self.reply = "my network hasn't learned to change lanes yet"
            return self.reply
        if steps[0].do == "cancel":
            if self.started and self.steps[0].do == "turn":
                self.redirect()
            self.steps, self.started, self.hold = steps[1:], None, False
            self.reply = "ok, forget that"
            return self.reply
        if self.started and self.steps[0].do == "turn" and steps[0].do in ("turn", "lane"):
            self.redirect()                          # the old turn is off
        self.steps, self.started = list(steps), None
        self.reply = "ok: " + ", then ".join(map(str, steps))
        return self.reply

    # ---------- every tick ----------
    def tick(self, state):
        """Starts, watches and finishes steps."""
        if self.hold and hasattr(self.world, "judge"):
            self.world.judge.still = 0               # waiting for me is not being stuck
        while self.steps:
            if self.started is None:
                self.started = self.steps[0]
                self.mark = self.begin(self.steps[0], state)
            if not self.over(self.steps[0], state):
                break
            self.finish()
        busy = self.started and self.started.do in ("turn", "lane")
        if not busy and state.route_length - state.progress < 200:
            self.redirect()                          # the drive goes on until I stop it

    def begin(self, step, state):
        """Returns the number `over` compares with: metres driven, or a time."""
        if step.do == "turn":
            self.hold, turns = False, [step]
            for later in self.steps[1:]:             # "straight, then right": plan them together
                if later.do != "turn":
                    break
                turns.append(later)
            out = self.redirect([{"turn": s.side, "skip": s.skip} for s in turns])
            if not out["turned"]:
                self.reply = f"I can't find a way to {step}, I'll keep going"
                self.steps = [step]                  # what came after it no longer fits
                return state.driven
            return state.driven + out["turned"][0]["in"] + 12
        if step.do == "lane":
            self.hold = False
            return None                              # waits for a gap first
        if step.do == "speed":
            self.speed(step, state)
        if step.do in ("stop", "go"):
            self.hold = step.do == "stop"
        self.quiet = 0.0
        return state.time + step.seconds

    def over(self, step, state):
        if step.do == "turn":
            return state.driven >= self.mark
        if step.do == "lane":
            if self.mark is None:
                if self.gap(step.side, state):
                    out = self.redirect(lane=-1 if step.side == "left" else 1)
                    if not out["lane"]:
                        self.reply = f"I can't move {step.side} here"
                    self.mark = state.driven + (35 if out["lane"] else 0)
                return False
            return state.driven >= self.mark
        if step.do == "stop":
            return abs(state.speed) < 0.3
        if step.do == "wait":
            if step.until == "me":
                return False                         # hear() ends it
            if step.until == "seconds":
                return state.time >= self.mark
            if step.until == "light":
                return not self.hold or not state.light or state.light["colour"] == "green"
            near = any(o["kind"] != "parked" and -1 < o["x"] < 14 and abs(o["y"]) < 4 for o in state.objects)
            self.quiet = state.time if near or not self.quiet else self.quiet
            return state.time - self.quiet > 1.0
        return True

    def finish(self):
        done = self.steps.pop(0)
        self.started = None
        if done.do == "wait":
            self.hold = False

    def speed(self, step, state):
        limit = state.speed_limit / MPH
        now = self.cap / MPH if self.cap else limit
        if step.change and step.mph < 0 and not self.cap:
            now = min(limit, max(state.speed / MPH, 10))
        want = max(5, round(now + step.mph)) if step.change else step.mph
        self.cap = want * MPH if 0 < want < limit else None
        if want > limit + 1:
            self.reply = f"the limit here is {limit:.0f}, I'll do that"
        elif self.cap:
            self.reply = f"ok, {want:.0f} mph"

    def gap(self, side, state):
        """Nobody beside us or coming up in the lane we want."""
        middle = -SIDE if side == "left" else SIDE
        return not any(o["kind"] != "parked" and abs(o["y"] - middle) < 1.8 and
                       -10 - 2 * max(0.0, o["speed"] - state.speed) < o["x"] < 9 for o in state.objects)

    def redirect(self, turns=(), lane=0):
        return self.world.engine.ask("redirect", turns=list(turns), metres=ROUTE, lane=lane)[0]

    # ---------- the pedals ----------
    def control(self, state, control, dt):
        """The driver's control, held back to what I allow."""
        goal = 0.0 if self.hold else self.cap or ANY
        if goal == ANY:
            self.allow = ANY
            return control
        self.allow = max(goal, min(self.allow, state.speed + 0.5) - EASY * dt) if goal < self.allow else goal
        gas = min(0.7, max(0.0, self.allow - state.speed) * 0.4)
        brake = min(1.0, max(0.0, state.speed - self.allow - 0.1) * 0.6)
        if self.allow < 0.5:
            gas, brake = 0.0, max(brake, 0.4)
        control.gas, control.brake = min(control.gas, gas), max(control.brake, brake)
        return control

    @property
    def doing(self):
        return str(self.steps[0]) if self.steps else ""
