"""Turns a sentence into steps from a fixed list. Nothing here drives; voice.commander does.

"slow down, then turn left at the light"  ->  [speed -5, turn left]
"stop and wait until I open the garage, then go"  ->  [stop, wait for me ("open the garage"), go]

Plain rules first: they are instant and always give the same answer. Sentences they don't understand can go to a small
language model on this PC (voice.ask_llm). Its answer has to pass the same check as everything else.
"""
import re
from dataclasses import asdict, dataclass

TURNS = ("left", "right", "straight")
WAITS = ("me", "seconds", "light", "clear")
DO = ("turn", "lane", "speed", "stop", "go", "wait", "cancel", "cannot")
MPH = 0.44704


@dataclass
class Step:
    do: str
    side: str = ""            # turn: left, right, straight. lane: left, right
    skip: int = 0             # turn: how many of those turns to pass first ("the second left" = 1)
    mph: float = 0.0          # speed: the new limit, or the change when `change` is set
    change: bool = False
    until: str = ""           # wait: me, seconds, light, clear
    seconds: float = 0.0
    words: str = ""           # what I said: which thing to wait for, or what it can't do yet

    def __str__(self):
        if self.do == "turn":
            which = ["", " at the second one", " at the third one"][self.skip]
            return "go straight" if self.side == "straight" else f"turn {self.side}{which}"
        if self.do == "lane":
            return f"move over to the {self.side}"
        if self.do == "speed":
            if self.change:
                return "slow down" if self.mph < 0 else "speed up"
            return f"drive {self.mph:.0f} mph" if self.mph else "normal speed"
        if self.do == "wait":
            return {"me": f"wait until you {self.words}" if self.words else "wait for you", "light": "wait for the green light",
                    "seconds": f"wait {self.seconds:.0f} s", "clear": "wait until it's clear"}[self.until]
        if self.do == "cannot":
            return f"can't do that yet: {self.words}"
        return {"stop": "stop", "go": "go", "cancel": "forget that"}[self.do]


def check(step):
    """The step if it is a sensible one, else None. Everything passes through here, the language model's answers too."""
    if step.do not in DO:
        return None
    if step.do == "turn" and step.side not in TURNS or step.do == "lane" and step.side not in TURNS[:2]:
        return None
    if not 0 <= step.skip <= 2:
        return None
    if step.do == "wait" and (step.until not in WAITS or step.until == "seconds" and not 0 < step.seconds <= 600):
        return None
    if step.do == "speed" and not (-30 <= step.mph <= 30 if step.change else step.mph == 0 or 3 <= step.mph <= 50):
        return None
    return step


def as_dicts(steps):
    return [{k: v for k, v in asdict(s).items() if v not in ("", 0, False)} for s in steps]


NUMBERS = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                      "fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
SMALL = r"(?:the |a |an |my |this |that |next |first |second |upcoming )*"

# asked for, understood, and not learned yet
NOT_YET = [
    (r"\bpark\b|\bparking\b", "park"),
    (r"\bpull (?:over|up|in|into|out)\b", "pull over"),
    (r"\b(?:back|reverse) (?:up|in|into|out)\b|\breverse\b|\bback it\b", "drive backwards"),
    (r"\bu[- ]?turn\b|\bturn (?:it )?around\b", "make a U-turn"),
    (r"\bdrive[- ]?(?:thru|through)\b", "use a drive-thru"),
    (r"\bdriveway\b", "use a driveway"),
    (r"\blet (?:him|her|it|them|that|this|the)\b.*\b(?:pass|by|go)\b|\b(?:pass|overtake|go around)\b", "get around someone or let them by"),
    (r"\b(?:on|onto|at)\s+(?!the\b|this\b|that\b|my\b)[a-z0-9 ]*\b(?:street|avenue|st|ave|broadway|road|drive|place)\b|\b(?:on|onto) \d+(?:st|nd|rd|th)\b",
     "find a street by its name"),
    (r"\btake me\b|\bdrive (?:me )?to\b|\bgo to\b|\bnavigate\b", "drive to a place"),
]


def tidy(text):
    text = re.sub(r"[^a-z0-9' ,.;-]", " ", text.lower().replace("’", "'"))
    text = re.sub(r"\b(%s)[- ](%s)\b" % ("|".join(TENS), "|".join(list(NUMBERS)[1:10])),
                  lambda m: str(TENS[m[1]] + NUMBERS[m[2]]), text)
    text = re.sub(r"\b(%s)\b" % "|".join(list(NUMBERS) + list(TENS)), lambda m: str({**NUMBERS, **TENS}[m[1]]), text)
    text = re.sub(r"\b(?:hey |ok |okay )?(?:car|tesla)\b|\b(?:hey|please|just|uh|um|like|actually|can you|could you|i want you to|i need you to|go ahead and)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip(" ,.;")


# "someone's behind me, let them pass": the first part is the reason, not an order
REASON = r"(?:someone|somebody|there|there's|he|he's|she's|they|they're|this guy|that guy|it's|we're late|we are late|i'm late|the \w+ is)\b.*"


def parts(text):
    """Cuts a sentence into orders: at "then", and at commas or "and" when a new order starts there."""
    start = (r"(?:turn|take|make|hang|go|keep|slow|speed|stop|wait|hold|drive|change|switch|move|get|merge|cancel|never|forget|pull|park|back|"
             r"reverse|continue|hit|come|let|left|right|when|once|after|start|resume|set|do)\b")
    cut = re.split(r"[,.;]*\s*\b(?:and then|then|after that|and after that)\b[\s,]*|[,;]\s*(?:and\s+)?(?=%s)|\.\s+|\s+and\s+(?=%s)" % (start, start), text)
    return [p.strip(" ,.;") for p in cut if p and p.strip(" ,.;")]


def number(text, unit):
    found = re.search(r"(\d+(?:\.\d+)?)\s*(?:%s)" % unit, text)
    return float(found[1]) if found else None


def skips(text):
    """"the second left", "left after the next light": how many to pass."""
    if re.search(r"\b(?:third|3rd)\b", text):
        return 2
    return int(bool(re.search(r"\b(?:second|2nd)\b|\bafter (?:the |this |that )?(?:next |first )?(?:light|intersection|street|one|block)\b|\bnot (?:this|the next) one\b", text)))


def waiting(text):
    """The step for "until ...", "for ... seconds", "when ...", or None."""
    span = number(text, r"seconds?|secs?|s\b")
    if span is None and number(text, r"minutes?|mins?") is not None:
        span = 60 * number(text, r"minutes?|mins?")
    if span is not None:
        return Step("wait", until="seconds", seconds=span)
    if re.search(r"\blight\b.*\bgreen\b|\bgreen\b.*\blight\b|\bgreen\b|\blight (?:changes|turns)\b|\bfor (?:the|this|that) light\b", text):
        return Step("wait", until="light")
    mine = re.search(r"\b(?:until|till|when|once|for me to)\b (?:i |i've |i'm |i am |i have )?(.*)", text)
    if mine and re.search(r"\b(?:i|i've|i'm|me)\b", text):
        words = re.sub(r"^(?:to|have|tell you(?: to)?|say(?: so)?)\b\s*", "", mine[1]).strip()
        return Step("wait", until="me", words="" if words in ("", "go", "ready", "it's ok", "ok") else words)
    if re.search(r"\b(?:clear|gone|pass(?:es|ed)?|cross(?:es|ed)?|goes?|out of the way|moves?)\b", text) and re.search(r"\b(?:until|till|when|once|for|after|let)\b", text):
        return Step("wait", until="clear")
    if mine:                                                     # "until the garage is open": only I can tell it that
        return Step("wait", until="me", words=mine[1].strip())
    return None


def one(text):
    """The steps in one part of a sentence; [] when it isn't understood."""
    if re.search(r"\b(?:never ?mind|forget (?:it|that)|cancel|ignore that|scratch that)\b", text):
        return [Step("cancel")]
    halt = re.search(r"\b(?:stop|halt|whoa|freeze|come to a stop|hit the brakes?)\b", text)
    if re.search(r"\b(?:don't|do not|not)\b", text):             # "don't turn here": too easy to get backwards
        return []
    wait = waiting(text) if re.search(r"\b(?:wait|hold|until|till|stay|when|once|let)\b", text) or halt else None
    for pattern, name in NOT_YET:
        if re.search(pattern, text) and not (wait and re.match(r"(?:wait|hold|stay|stop)\b", text)):
            return [Step("cannot", words=name)]
    side = re.search(r"\b(left|right)\b", text)
    if re.search(r"\blanes?\b|\bmerge\b|\b(?:move|get|scoot|slide) over\b", text) and side:
        return [Step("lane", side=side[1])]
    if side and (re.search(r"\b(?:turn|take|make|hang|go|do|hit)\b", text) or re.fullmatch(SMALL + r"(?:left|right)(?: turn)?(?: here| at .*| on .*)?", text)):
        return ([wait] if wait and wait.until != "me" and re.match(r"(?:when|once|wait)", text) else []) + [Step("turn", side=side[1], skip=skips(text))]
    if halt:
        return [Step("stop")] + ([wait] if wait else [])
    if re.search(r"\b(?:wait|hold on|hold up|hold|stay)\b", text) or wait and re.match(r"(?:until|till)\b", text):
        if wait and wait.until == "light":                       # it stops for red lights anyway
            return [wait]
        return [Step("stop"), wait or Step("wait", until="me")]
    if re.search(r"\b(?:go|keep(?: going)?|continue|drive|head)\b.*\bstraight\b|\bstraight\b", text):
        return [Step("turn", side="straight")]
    mph = number(text, r"mph|miles(?: an| per)? hour|miles")
    if mph is None and re.search(r"\b(?:drive|go|do|speed|down|up|to)\b", text):
        mph = number(text, r"$|\b(?!\s*(?:feet|seconds?|minutes?|m\b|meters?))")
    if mph is not None:
        by = re.search(r"\b(?:by|\d+\s*(?:mph )?(?:slower|faster))\b", text)
        if not by:
            return [Step("speed", mph=mph)]
        return [Step("speed", mph=-mph if re.search(r"\b(?:slow|slower|down)\b", text) else mph, change=True)]
    if re.search(r"\b(?:slow(?:er)?|slow down|ease off|too fast)\b", text):
        return [Step("speed", mph=-5, change=True)]
    if re.search(r"\b(?:speed up|faster|too slow|hurry)\b", text):
        return [Step("speed", mph=5, change=True)]
    if re.search(r"\b(?:normal speed|speed limit|regular speed)\b", text):
        return [Step("speed")]
    if re.search(r"\b(?:go|continue|resume|keep going|start|drive|green light|all clear|carry on|move)\b", text) or re.fullmatch(r"(?:ok|okay|ready|now|i'm ready|we're good|you're good|good|done|yes|yep)", text):
        return ([wait] if wait and re.match(r"(?:when|once|after)", text) else []) + [Step("go")]
    return []


def understand(text):
    """All steps, or [] when any part of the sentence isn't understood: half an order is worse than none."""
    steps, said = [], parts(tidy(text))
    for part in said:
        found = one(part)
        if not found and len(said) > 1 and re.fullmatch(REASON, part):
            continue
        if not found or any(check(s) is None for s in found):
            return []
        steps += [s for n, s in enumerate(found) if n or s.do != "stop" or not steps or steps[-1].do != "stop"]
    return steps


SKIP = set("i i've i'm the a an is it it's my open opened to you up now ok okay that this until for has have done and are was be been be "
           "go get got".split())


def answers(waiting_for, text):
    """Does this sentence end the wait? "go" always does; "the garage is open" ends "until I open the garage"."""
    words = lambda t: {re.sub(r"(?:'s|s|ed|ing)$", "", w) for w in re.findall(r"[a-z']+", t.lower()) if w not in SKIP}
    if re.search(r"\b(?:not|isn't|don't|wait|stop|hold)\b", text.lower()):
        return False
    if words(waiting_for) & words(text):
        return True
    return [s.do for s in understand(text)] == ["go"]
