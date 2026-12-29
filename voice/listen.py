"""The microphone and speech to text, on this PC. Hold a key, talk, let go.

    python -m pip install faster-whisper sounddevice
    python -m voice.listen            test: records 5 seconds and shows what it understood

Runs on the processor, so it doesn't take the graphics card away from the network. The model downloads once.
"""
import sys
import time
from queue import Empty, Queue
from threading import Thread
import numpy as np
from voice.ask_llm import ask
from voice.plan import understand

RATE = 16_000
MODEL = "small.en"
SHORT = 0.35             # s; a shorter press was a mistake
HINT = "Turn left at the next light. Take the second right. Slow down to 15 miles per hour. Stop and wait until I open the garage, then go."


def load(model=MODEL):
    from faster_whisper import WhisperModel
    return WhisperModel(model, device="cpu", compute_type="int8")


def to_text(model, sound):
    """What was said, or "" for noise."""
    parts, _ = model.transcribe(sound, language="en", beam_size=5, initial_prompt=HINT, condition_on_previous_text=False)
    return " ".join(p.text.strip() for p in parts if p.no_speech_prob < 0.6).strip()


class Ears:
    """press() and release() around talking, or type(text). get() gives (text, steps) when one is ready.
    Listening and thinking happen on another thread, so the drive never waits for them."""

    def __init__(self, model=None, microphone=True):
        self.model, self.sound, self.todo, self.done = model, [], Queue(), Queue()
        self.talking, self.stream, self.trouble = False, None, ""
        if microphone:
            try:
                import sounddevice
                self.model = model or load()
                self.stream = sounddevice.InputStream(samplerate=RATE, channels=1, dtype="float32", callback=self.hear)
                self.stream.start()
            except Exception as problem:                     # no package, no microphone, no internet for the model
                self.trouble, self.stream = f"no microphone ({problem}); you can still type", None
        self.thread = Thread(target=self.work, daemon=True)
        self.thread.start()

    def hear(self, data, frames, when, status):
        if self.talking:
            self.sound.append(data[:, 0].copy())

    def press(self):
        self.sound, self.talking = [], True

    def release(self):
        if self.talking:
            self.talking = False
            sound = np.concatenate(self.sound) if self.sound else np.zeros(0, np.float32)
            if len(sound) > SHORT * RATE:
                self.todo.put(sound)

    def type(self, text):
        self.todo.put(text)

    def work(self):
        while (job := self.todo.get()) is not None:
            try:
                text = job if isinstance(job, str) else to_text(self.model, job)
                if text:
                    self.done.put((text, understand(text) or ask(text)))
            except Exception as problem:
                self.trouble = str(problem)


    def get(self):
        try:
            return self.done.get_nowait()
        except Empty:
            return None

    def close(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
        self.todo.put(None)


def main():
    print("loading the speech model (the first time it downloads)...")
    ears = Ears()
    if ears.trouble:
        raise SystemExit(ears.trouble)
    ears.press()
    print("talk now, 5 seconds: for example \"slow down, then turn left at the next light\"")
    time.sleep(5)
    began = time.perf_counter()
    ears.release()
    text, steps = ears.done.get()
    print(f'heard: "{text}"   ({time.perf_counter() - began:.2f} s)')
    print("steps:", ", ".join(map(str, steps)) or "not understood")
    ears.close()


if __name__ == "__main__":
    sys.exit(main())
