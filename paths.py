"""Project folders, resolved from this file's location so scripts work from any working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
DATA = ROOT / "data"
DRIVES = DATA / "drives"
SCHOOL = DATA / "school"
EXAM = ROOT / "exam"

# models/ is gitignored, so a fresh clone doesn't have it yet
MODELS.mkdir(exist_ok=True)
LOGS.mkdir(exist_ok=True)
