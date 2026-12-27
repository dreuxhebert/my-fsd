"""Project folders, resolved from this file's location so scripts work from any working directory.

Jaywalk recordings and weights stay apart from the CARLA ones on the `carla` branch:
CARLA used data/coach, data/drives and models/brain.pt. This version uses data/jaywalk and models/jaywalk.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models" / "jaywalk"
CARLA_BRAIN = ROOT / "models" / "brain.pt"     # optional start for training; never written by this version
LOGS = ROOT / "logs"
DATA = ROOT / "data" / "jaywalk"
RULES = DATA / "rules"
DRIVES = DATA / "drives"
EXAM = ROOT / "exam"

# models/ is gitignored, so a fresh clone doesn't have it yet
MODELS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(exist_ok=True)


def jaywalk_root():
    """Where jaywalk is installed. JAYWALK wins, then jaywalk_home.txt, then the usual Windows folder."""
    env = os.environ.get("JAYWALK")
    if env:
        return Path(env)
    hint = ROOT / "jaywalk_home.txt"
    if hint.is_file():
        return Path(hint.read_text(encoding="utf-8").strip())
    windows = Path(r"C:\Users\dreux\jaywalk")
    if windows.is_dir():
        return windows
    sibling = ROOT.parent / "jaywalk"
    if sibling.is_dir():
        return sibling
    raise SystemExit("jaywalk was not found. Set JAYWALK to its folder, for example C:\\Users\\dreux\\jaywalk")


def use_jaywalk():
    """Put jaywalk on sys.path so `import jaywalk` works without installing it into this repo."""
    root = jaywalk_root()
    if not (root / "jaywalk").is_dir():
        raise SystemExit(f"{root} does not look like a jaywalk checkout")
    path = str(root)
    if path not in sys.path:
        sys.path.insert(0, path)
    return root
