"""Trains the camera network (models/jaywalk/brain.pt) on jaywalk Rules recordings and corrections.

python -m driver.train --fresh              new network, starting from ImageNet ResNet-18 weights
python -m driver.train --fresh --from-carla copy only the ResNet-18 backbone from the CARLA models/brain.pt
python -m driver.train                      continue from models/jaywalk/brain.pt
  --rounds 20    more or fewer rounds (default 20)
  --lr 0.0001    learning rate (default 0.0003 fresh, 0.00003 continuing)
"""
import csv
import os
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from car.cameras import MAIN
from driver.model import Brain, CAMERAS, FAR, TIMES, views
from paths import CARLA_BRAIN, DRIVES, MODELS, RULES

BATCH = 48           # 8 views; a bit smaller than the old 4-camera batch so a 16 GB card still fits
STEPS = 1000         # batches per round
TESTS = 4000         # held-out moments scored after every round
WORKERS = 12         # picture-loading threads

def where_at(lane, far):
    """Points `far` m along the lane polyline (8 points ahead of the car), starting at the car."""
    lane = np.vstack([[0.0, 0.0], lane])
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(lane, axis=0).T))])
    return np.column_stack([np.interp(far, along, lane[:, 0]), np.interp(far, along, lane[:, 1])])

def coach_drives():
    """Rules driving and correction labels. Label: the lane ahead (where), at the distance covered (how fast)."""
    if not os.path.exists(RULES / "data.csv"):
        return []
    out = []
    with open(RULES / "data.csv", newline="") as f:
        for r in csv.DictReader(f):
            try:
                far = [float(r[f"d{i}"]) for i in range(4)]
                lane = np.array([float(r[f"p{i}"]) for i in range(16)]).reshape(8, 2)
            except (TypeError, ValueError):      # half-written last row
                continue
            if far[3] > float(r["route_left"]):
                continue                         # the label would run past the end of the route
            session, frame = r["frame"].split("/")
            who = "fix" if session.startswith("fix_") else "coach"
            out.append((f"{RULES}/{r['frame']}", float(r["speed"]), int(r["command"]), where_at(lane, far), who,
                        (session, int(frame) // 300), (float(r["car_gap"]), float(r["light_gap"]))))
    return out

def my_drives():
    """Optional recordings of my own driving in jaywalk; the label is the path actually driven over the next 2 s.
    Sessions whose main camera is missing or tiny are skipped. CARLA drives in data/drives are not read."""
    if not os.path.exists(DRIVES / "data.csv"):
        return []
    with open(DRIVES / "data.csv") as f:
        rows = list(csv.DictReader(f))
    drives, current, usable = [], [], {}
    for row in rows:
        session = row["frame"].split("/")[0]
        if session not in usable:
            first = cv2.imread(f"{DRIVES}/{row['frame']}_{MAIN}.jpg")
            usable[session] = first is not None and first.shape[1] >= 640
        if not usable[session]:
            continue
        one = {k: (v if k == "frame" else float(v)) for k, v in row.items()}
        if current:
            last = current[-1]
            jumped = np.hypot(one["x"] - last["x"], one["y"] - last["y"]) > 4
            late = not 0 < one["time"] - last["time"] < 0.8
            if jumped or late or session != last["frame"].split("/")[0]:
                drives.append(current)
                current = []
        current.append(one)
    if current:
        drives.append(current)
    out = []
    for drive in drives:
        t, x, y = (np.array([r[k] for r in drive]) for k in ("time", "x", "y"))
        for r in drive:
            later = r["time"] + np.array(TIMES)
            if later[-1] > t[-1]:
                break
            dx, dy = np.interp(later, t, x) - r["x"], np.interp(later, t, y) - r["y"]
            yaw = np.radians(r["yaw"])
            path = np.column_stack([dx * np.cos(yaw) + dy * np.sin(yaw), -dx * np.sin(yaw) + dy * np.cos(yaw)])
            out.append((f"{DRIVES}/{r['frame']}", r["speed"], int(r["command"]), path, "me",
                        (r["frame"].split("/")[0], int(r["time"] // 30)), (r["car_gap"], r["light_gap"])))
    return out

def is_test_block(block):
    """Deterministic ~10% holdout by hashed 30 s chunk, so test chunks are never trained on in any run."""
    return zlib.crc32(str(block).encode()) % 10 == 0

def kind_of(speed, path):
    end = np.hypot(*(path[3] - path[2])) / 0.5
    if speed < 0.5:
        return "starting" if end > 1 else "stopped"
    if end < speed - 2:
        return "slowing"
    return "turning" if abs(path[3][1]) > 2 else "cruising"

def load(name):
    """All views of one moment. Main is decoded full size for the crop; the others can be halved."""
    pictures = {}
    for camera in CAMERAS:
        how = cv2.IMREAD_COLOR if camera == MAIN else cv2.IMREAD_REDUCED_COLOR_2
        picture = cv2.imread(f"{name}_{camera}.jpg", how)
        if picture is None:
            raise FileNotFoundError(f"{name}_{camera}.jpg is missing or broken")
        pictures[camera] = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
    return views(pictures)

def train(rounds=20, fresh=False, lr=None, from_carla=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    if not fresh and not os.path.exists(MODELS / "brain.pt"):
        fresh = True
    examples = coach_drives() + my_drives()
    mine = sum(e[4] == "me" for e in examples)
    fixes = sum(e[4] == "fix" for e in examples)
    print(f"moments: {len(examples) - mine - fixes} from Rules, {fixes} corrections, {mine} from me")
    if len(examples) < 500:
        print("not enough yet, record more with python -m coach.record")
        return
    names = [e[0] for e in examples]
    speeds = torch.tensor([e[1] for e in examples], dtype=torch.float32)
    commands = torch.tensor([e[2] for e in examples])
    paths = torch.from_numpy(np.array([e[3] for e in examples], dtype=np.float32))
    gaps = torch.tensor([e[6] for e in examples], dtype=torch.float32)
    there = (gaps < FAR).float()
    kinds = np.array([kind_of(e[1], e[3]) for e in examples])

    picker = np.random.default_rng()
    is_test = np.array([is_test_block(e[5]) for e in examples])
    learn, test = np.where(~is_test)[0], np.where(is_test)[0]
    test = test[::int(np.ceil(len(test) / TESTS))]     # deterministic subsample
    print(f"training on {len(learn)}, testing on {len(test)}: " +
          ", ".join(f"{k} {(kinds == k).sum()}" for k in sorted(set(kinds))))
    print(f"with a car close ahead: {int(there[:, 0].sum())}, with a red light ahead: {int(there[:, 1].sum())}")

    # rare situations (starting, slowing, turning, lights) are picked more often than plain cruising
    groups = np.array([f"{k}{int(a)}{int(b)}" for k, (a, b) in zip(kinds, there.tolist())])
    counts = dict(zip(*np.unique(groups[learn], return_counts=True)))
    chance = np.array([counts[g] ** -0.5 for g in groups[learn]])
    chance *= np.array([1.0 if examples[i][4] == "coach" else 4.0 for i in learn])     # takeovers fix its own mistakes
    chance /= chance.sum()

    start = None
    if from_carla:
        if not os.path.exists(CARLA_BRAIN):
            print("models/brain.pt (CARLA weights) was not found. Train with --fresh, or copy that file in.")
            return
        start = CARLA_BRAIN
        print("copying the ResNet-18 backbone from the CARLA models/brain.pt; heads stay new")
    brain = Brain(ready_made=fresh and start is None).to(device, memory_format=torch.channels_last)
    if start is not None:
        try:
            n = brain.load_backbone(start, device)
            print(f"loaded {n} backbone tensors from {start}")
        except RuntimeError as problem:
            print(problem)
            return
    elif not fresh:
        try:
            brain.load_state_dict(torch.load(MODELS / "brain.pt", map_location=device))
        except RuntimeError:
            print("models/jaywalk/brain.pt does not match this camera rig. Use --fresh to train a new one.")
            return
        print("continuing from the last models/jaywalk/brain.pt")
    # lower LR when fine-tuning, to avoid forgetting
    top = lr or (3e-4 if fresh and start is None else 3e-5)
    optimizer = torch.optim.AdamW(brain.parameters(), lr=top, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=top, total_steps=rounds * STEPS,
                                               pct_start=0.1 if fresh and start is None else 0.05)
    pool = ThreadPoolExecutor(WORKERS)
    ahead = ThreadPoolExecutor(3)

    def get(pick):
        return torch.from_numpy(np.stack(list(pool.map(load, [names[i] for i in pick]))))

    def check():
        """Predicted paths and detections on the held-out moments."""
        brain.eval()
        guesses, notices = [], []
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            for i in range(0, len(test), BATCH):
                pick = test[i:i + BATCH]
                path, notice = brain(get(pick).to(device), speeds[pick].to(device), commands[pick].to(device))
                guesses.append(path.float().cpu())
                notices.append(notice.float().cpu())
        off = torch.cat(guesses) - paths[test]
        return off.norm(dim=2).mean(1).numpy(), off.abs().mean(1).numpy(), torch.cat(notices)[:, [0, 2]] > 0

    best, keep = 999.0, None
    if not fresh:     # brain.pt is only overwritten by a round that beats it
        keep = check()
        best = float(keep[0].mean())
        print(f"  before training: misses by {best:.2f} meters")

    for number in range(rounds):
        began = time.time()
        brain.train()
        picks = picker.choice(learn, (STEPS, BATCH), p=chance)
        waiting = [ahead.submit(get, p) for p in picks[:6]]
        for i in range(STEPS):
            pictures = waiting.pop(0).result().to(device)
            if i + 6 < STEPS:
                waiting.append(ahead.submit(get, picks[i + 6]))
            pick = torch.from_numpy(picks[i])
            bright = torch.empty(BATCH, 1, 1, 1, 1, device=device).uniform_(0.7, 1.3)
            pictures = (pictures.float() * bright).clamp(0, 255)
            speed = speeds[pick].to(device)
            speed = (speed + torch.randn_like(speed) * 0.5).clamp(min=0)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                path, notice = brain(pictures, speed, commands[pick].to(device))
            path, notice = path.float(), notice.float()
            real, far = there[pick].to(device), (gaps[pick] / FAR).clamp(0, 1).to(device)
            drive_loss = F.smooth_l1_loss(path, paths[pick].to(device))
            see_loss = F.binary_cross_entropy_with_logits(notice[:, [0, 2]], real)
            far_loss = (F.smooth_l1_loss(notice[:, [1, 3]], far, reduction="none") * real).sum() / real.sum().clamp(min=1)
            loss = drive_loss + 0.5 * see_loss + far_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(brain.parameters(), 5.0)
            optimizer.step()
            plan.step()
            if number == 0 and i + 1 == 100:
                left = (time.time() - began) / 100 * STEPS * rounds / 60
                print(f"  about {left:.0f} minutes for all {rounds} rounds")

        result = check()
        miss = float(result[0].mean())
        note = ""
        if miss < best:
            best, keep = miss, result
            torch.save(brain.state_dict(), MODELS / "brain.pt")
            note = "  saved"
        print(f"  round {number + 1}: misses by {miss:.2f} meters ({time.time() - began:.0f}s){note}")
    pool.shutdown()
    ahead.shutdown()

    miss, sides, seen = keep
    print("\nbest round, on moments it never trained on:")
    for kind in sorted(set(kinds[test])):
        these = kinds[test] == kind
        print(f"  {kind:9} {miss[these].mean():.2f} m off  (speed {sides[these, 0].mean():.2f}, "
              f"steering {sides[these, 1].mean():.2f}, {these.sum()} tested)")
    for n, what in enumerate(["cars ahead", "red lights"]):
        real, found = there[test][:, n] > 0, seen[:, n]
        if real.any() and (~real).any():
            print(f"  {what}: spots {100 * found[real].float().mean():.0f}% of them ({int(real.sum())} tested), "
                  f"false alarms {100 * found[~real].float().mean():.0f}% of the time ({int((~real).sum())} tested)")

if __name__ == "__main__":
    train(rounds=int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 20,
          fresh="--fresh" in sys.argv or "--from-carla" in sys.argv,
          lr=float(sys.argv[sys.argv.index("--lr") + 1]) if "--lr" in sys.argv else None,
          from_carla="--from-carla" in sys.argv)
