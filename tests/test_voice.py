"""Offline checks for talking to the car: no microphone, speech model, Ollama or jaywalk needed.

python -m tests.test_voice
"""
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
import numpy as np

os.environ.setdefault("JAYWALK", "/tmp/jaywalk-src")

from setup import add_voice_route as route
from voice import listen
from voice.ask_llm import ask
from voice.commander import Commander
from voice.plan import MPH, answers, understand

SENTENCES = {
    "Turn left at the next light.": "turn left",
    "Hey, can you take the next right please?": "turn right",
    "Take the second left.": "turn left at the second one",
    "Slow down, then turn left": "slow down, turn left",
    "drive twenty five miles per hour": "drive 25 mph",
    "Slow down to 15.": "drive 15 mph",
    "Go straight, then take a right, and then a left": "go straight, turn right, turn left",
    "Stop and wait until I open the garage, then go.": "stop, wait until you open the garage, go",
    "stop for ten seconds then keep going": "stop, wait 10 s, go",
    "wait for that person to cross, then go": "stop, wait until it's clear, go",
    "Wait for the light to turn green, then turn right.": "wait for the green light, turn right",
    "change lanes to the left": "move over to the left",
    "Never mind.": "forget that",
    "okay go ahead": "go",
    "You're going too fast": "slow down",
    "Pull over": "can't do that yet: pull over",
    "turn right on 14th street": "can't do that yet: find a street by its name",
    # not orders, or too easy to get wrong
    "Don't turn here": "", "that's right": "", "all right": "", "what's the weather like": "",
    "turn left and make me a sandwich": "",
}


class Road:
    """Stands in for jaywalk: a car on a straight road, and a route that says yes."""

    def __init__(self, answer=None):
        self.engine, self.judge, self.asked, self.answer = self, SimpleNamespace(still=50), [], answer
        self.state = SimpleNamespace(time=0.0, speed=0.0, driven=0.0, progress=0.0, route_length=400.0, speed_limit=25 * MPH, light=None, objects=[])

    def ask(self, order, turns, metres, lane):
        self.asked.append(([(t["turn"], t["skip"]) for t in turns], lane))
        self.state.route_length = self.state.progress + metres
        return self.answer or {"turned": [{"turn": t["turn"], "in": 60 * (n + 1)} for n, t in enumerate(turns)], "missed": [], "lane": lane}, None

    def drive(self, commander, seconds, dt=0.05):
        s = self.state
        for _ in range(round(seconds / dt)):
            commander.tick(s)
            push = (s.speed_limit - s.speed) * 0.6
            c = commander.control(s, SimpleNamespace(gas=max(0, min(1, push)), brake=0.0), dt)
            s.speed = max(0.0, s.speed + (4 * c.gas - 8 * c.brake - 0.1) * dt)
            s.driven += s.speed * dt
            s.progress += s.speed * dt
            s.time += dt


class VoiceTests(unittest.TestCase):
    def say(self, car, text):
        return car.hear(text, understand(text))

    def test_sentences(self):
        for text, want in SENTENCES.items():
            self.assertEqual(", ".join(map(str, understand(text))), want, text)

    def test_ending_a_wait(self):
        self.assertTrue(answers("open the garage", "the garage is open"))
        self.assertTrue(answers("open the garage", "okay go"))
        self.assertFalse(answers("open the garage", "the garage is not open"))
        self.assertFalse(answers("open the garage", "turn left"))

    def test_garage(self):
        road = Road()
        car = Commander(road)
        road.drive(car, 10)
        self.assertGreater(road.state.speed, 9)
        self.say(car, "Stop and wait until I open the garage, then go")
        road.drive(car, 120)
        self.assertLess(road.state.speed, 0.1)
        self.assertEqual((car.doing, road.judge.still), ("wait until you open the garage", 0))
        self.say(car, "the garage is open")
        road.drive(car, 8)
        self.assertGreater(road.state.speed, 8)

    def test_stops_gently(self):
        road = Road()
        car = Commander(road)
        road.drive(car, 10)
        self.say(car, "stop")
        hardest, before = 0.0, road.state.speed
        for _ in range(200):
            road.drive(car, 0.05)
            hardest, before = max(hardest, (before - road.state.speed) / 0.05), road.state.speed
        self.assertLess(before, 0.1)
        self.assertLess(hardest, 4.0)

    def test_speed(self):
        road = Road()
        car = Commander(road)
        road.drive(car, 10)
        self.say(car, "slow down to 15")
        road.drive(car, 10)
        self.assertAlmostEqual(road.state.speed / MPH, 15, delta=1.5)
        self.assertIn("limit", (self.say(car, "drive 45"), road.drive(car, 10), car.reply)[2])
        self.assertLess(road.state.speed / MPH, 26)
        self.assertGreater(road.state.speed / MPH, 23)

    def test_turns_go_to_the_route_in_order(self):
        road = Road()
        car = Commander(road)
        self.say(car, "go straight, then take the second right, then slow down to 10")
        road.drive(car, 1)
        self.assertEqual(road.asked[0], ([("straight", 0), ("right", 1)], 0))
        self.assertIsNone(car.cap)
        road.drive(car, 30)
        self.assertAlmostEqual(car.cap / MPH, 10, delta=0.1)

    def test_no_such_turn(self):
        car = Commander(Road({"turned": [], "missed": ["left"], "lane": 0}))
        self.say(car, "turn left")
        car.world.drive(car, 2)
        self.assertIn("can't find", car.reply)
        self.assertGreater(car.world.state.speed, 1)

    def test_lane_change_waits_for_a_gap(self):
        road = Road()
        car = Commander(road)
        road.state.objects = [{"kind": "car", "x": -4, "y": -3.1, "speed": 0}]
        self.say(car, "change lanes to the left")
        road.drive(car, 3)
        self.assertEqual(road.asked, [])
        road.state.objects = []
        road.drive(car, 1)
        self.assertEqual(road.asked, [([], -1)])
        self.assertIn("hasn't learned", self.say(Commander(road, lanes=False), "change lanes to the left"))

    def test_half_an_order_does_nothing(self):
        road = Road()
        car = Commander(road)
        self.assertIn("can't", self.say(car, "Pull into the driveway, wait until I open the garage, then back in."))
        self.assertEqual(car.steps, [])

    def test_language_model(self):
        answer = {}

        class Fake(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                body = json.dumps({"message": {"content": json.dumps(answer)}}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        server = HTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        answer["steps"] = [{"do": "speed", "mph": -5, "change": True}]
        self.assertEqual(str(ask("x", url)[0]), "slow down")
        for wrong in ({"do": "fly"}, {"do": "turn", "side": "up"}, {"do": "speed", "mph": 200}, {"do": "go", "gas": 1}):
            answer["steps"] = [wrong]
            self.assertEqual(ask("x", url), [], wrong)
        server.shutdown()
        server.server_close()
        self.assertEqual(ask("x", url, timeout=1), [])

    def test_ears(self):
        class Model:
            def transcribe(self, sound, **_):
                self.heard = len(sound)
                return [SimpleNamespace(text=" Turn left.", no_speech_prob=0.1), SimpleNamespace(text=" Thanks for watching!", no_speech_prob=0.9)], None
        ears = listen.Ears(Model(), microphone=False)
        ears.hear(np.ones((800, 1), np.float32), 800, None, None)         # not pressed: thrown away
        ears.press()
        for _ in range(20):
            ears.hear(np.ones((800, 1), np.float32), 800, None, None)
        ears.release()
        text, steps = ears.done.get(timeout=5)
        self.assertEqual((text, str(steps[0]), ears.model.heard), ("Turn left.", "turn left", 16_000))
        ears.press()
        ears.release()                                                    # too short
        ears.type("stop")
        self.assertEqual(ears.done.get(timeout=5)[0], "stop")
        ears.close()

    def test_jaywalk_change_can_be_undone(self):
        for line in ("\n", "\r\n"):
            with tempfile.TemporaryDirectory() as folder:
                file = Path(folder) / "bench.js"
                before = line.join(["a", route.BEFORE_ROUTE, "b", route.BEFORE_ORDER, "c"]).encode()
                file.write_bytes(before)
                self.assertEqual(route.change(file=file), "done")
                self.assertEqual(route.change(file=file), "already done")
                self.assertEqual(route.change(undo=True, file=file), "undone")
                self.assertEqual(file.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
