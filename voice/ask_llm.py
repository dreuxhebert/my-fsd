"""For sentences the rules in voice.plan don't understand: a small language model on this PC, through Ollama.

    install Ollama, then once:  ollama pull qwen3.5:4b

It can only answer with steps from the list, and voice.plan checks every one. Without Ollama nothing breaks: the car
says it didn't get that.
"""
import json
import urllib.request
from voice.plan import DO, TURNS, WAITS, Step, check

URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:4b"
SHAPE = {"type": "object", "required": ["steps"], "properties": {"steps": {"type": "array", "maxItems": 8, "items": {
    "type": "object", "required": ["do"], "additionalProperties": False, "properties": {
        "do": {"type": "string", "enum": list(DO)}, "side": {"type": "string", "enum": list(TURNS)},
        "skip": {"type": "integer"}, "mph": {"type": "number"}, "change": {"type": "boolean"},
        "until": {"type": "string", "enum": list(WAITS)}, "seconds": {"type": "number"}, "words": {"type": "string"}}}}}}
RULES = """You turn what a passenger says into steps for a self-driving car. Answer with JSON only.
do: turn (side; skip = how many such turns to pass first), lane (side left or right), speed (mph; change true means mph is
added to the current speed, negative is slower; mph 0 without change means normal speed), stop, go,
wait (until: me = until the passenger says it happened, with words; seconds; light; clear), cancel,
cannot (words = what was asked) for anything else the car would have to do: parking, reversing, passing, going to a place.
If the sentence is not an instruction for the car, answer {"steps": []}. Never guess a turn that wasn't asked for."""
SHOW = [("I feel like we're flying here", [{"do": "speed", "mph": -5, "change": True}]),
        ("hang here a sec while I grab the mail, I'll tell you", [{"do": "stop"}, {"do": "wait", "until": "me", "words": "grab the mail"}]),
        ("what a nice day", [])]


def ask(text, url=URL, model=MODEL, timeout=6):
    """The steps, or [] when there is no answer or any step is wrong."""
    chat = [{"role": "system", "content": RULES}]
    for said, steps in SHOW:
        chat += [{"role": "user", "content": said}, {"role": "assistant", "content": json.dumps({"steps": steps})}]
    body = {"model": model, "messages": chat + [{"role": "user", "content": text}], "stream": False, "think": False,
            "format": SHAPE, "options": {"temperature": 0}, "keep_alive": "30m"}
    try:
        request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            found = json.loads(json.loads(reply.read())["message"]["content"])["steps"]
        steps = [check(Step(**step)) for step in found]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    return [] if None in steps else steps
