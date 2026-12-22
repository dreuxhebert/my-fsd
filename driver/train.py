"""Trains the camera network (models/brain.pt) on my driving, takeovers and lane school.

python -m driver.train                     continue from models/brain.pt
python -m driver.train --fresh             start from ImageNet ResNet-18 weights
python -m driver.train --fresh --scratch   start from random weights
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
from driver.model import Brain, TIMES, TOP, BOTTOM, FAR
from paths import MODELS, DRIVES, SCHOOL

BATCH = 64
NEWEST = 150000      # cap on lane-school pictures (newest kept)

def load_rows():
    """Read data/drives/data.csv, split into continuous segments (break on jumps, time gaps or new sessions)."""
    with open(DRIVES / "data.csv") as f:
        rows = list(csv.DictReader(f))
    drives, current = [], []
    for row in rows:
        one = {k: (v if k == "frame" else float(v)) for k, v in row.items()}
        if current:
            last = current[-1]
            jumped = np.hypot(one["x"] - last["x"], one["y"] - last["y"]) > 4
            late = not 0 < one["time"] - last["time"] < 0.8
            if jumped or late or one["frame"].split("/")[0] != last["frame"].split("/")[0]:
                drives.append(current)
                current = []
        current.append(one)
    drives.append(current)
    return drives

def my_drives():
    """Examples from my driving; the label is the path actually driven over the next 2 s."""
    if not os.path.exists(DRIVES / "data.csv"):
        return []
    out = []
    for n, drive in enumerate(load_rows()):
        t, x, y = (np.array([r[k] for r in drive]) for k in ("time", "x", "y"))
        for r in drive:
            later = r["time"] + np.array(TIMES)
            if later[-1] > t[-1]:
                break
            dx, dy = np.interp(later, t, x) - r["x"], np.interp(later, t, y) - r["y"]
            yaw = np.radians(r["yaw"])
            path = np.column_stack([dx * np.cos(yaw) + dy * np.sin(yaw), -dx * np.sin(yaw) + dy * np.cos(yaw)])
            # 30 s chunk keyed by session name, so the train/test split is stable across runs
            block = ("me", r["frame"].split("/")[0], int(r["time"] // 30))
            who = "takeover" if r["frame"].startswith("takeover") else "me"
            out.append((f"{DRIVES}/" + r["frame"], r["speed"], int(r["command"]), path, who, block, (r["car_gap"], r["light_gap"])))
    return out

def school_drives():
    """Lane-school examples. Labels are lane geometry only (no speed); see on_lane()."""
    if not os.path.exists(SCHOOL / "data.csv"):
        return []
    out = []
    with open(SCHOOL / "data.csv") as f:
        for r in csv.DictReader(f):
            path = np.array([float(r[f"p{i}"]) for i in range(16)]).reshape(8, 2)
            session, frame = r["frame"].split("/")
            out.append((f"{SCHOOL}/" + r["frame"], float(r["speed"]), int(r["command"]), path, "lane",
                        (session, int(frame) // 600), (999.0, 999.0)))
    return out[-NEWEST:]

def is_test_block(block):
    """Deterministic ~10% holdout by hashed chunk, so test chunks are never trained on in any run."""
    return zlib.crc32(str(block).encode()) % 10 == 0

def kind_of(speed, path):
    end = np.hypot(*(path[3] - path[2])) / 0.5
    if speed < 0.5:
        return "starting" if end > 1 else "stopped"
    if end < speed - 2:
        return "slowing"
    return "turning" if abs(path[3][1]) > 2 else "cruising"

def on_lane(guess, lane):
    """Target for lane-school loss: each predicted point moved sideways onto the lane, never along it,
    so lane labels correct position without teaching speed."""
    zero = torch.zeros(len(guess), 1, 2, device=guess.device)
    far = torch.diff(torch.cat([zero, guess], 1), dim=1).norm(dim=2).cumsum(1)
    lane = torch.cat([zero, lane], 1)
    marks = torch.cat([zero[:, :, 0], torch.diff(lane, dim=1).norm(dim=2).cumsum(1)], 1)
    i = torch.searchsorted(marks.contiguous(), far.contiguous()).clamp(1, lane.shape[1] - 1)
    a, b = marks.gather(1, i - 1), marks.gather(1, i)
    part = ((far - a) / (b - a).clamp(min=0.01)).clamp(0, 1)[:, :, None]
    spread = i[:, :, None].expand(-1, -1, 2)
    start, end = lane.gather(1, spread - 1), lane.gather(1, spread)
    miss = start * (1 - part) + end * part - guess
    along = F.normalize(end - start, dim=2)
    return guess + miss - (miss * along).sum(2, keepdim=True) * along     # lateral component only

def load_picture(name):
    picture = cv2.imread(name + "_front.jpg")
    return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)[TOP:BOTTOM].transpose(2, 0, 1)

def train(rounds=12, steps=250, fresh=False, scratch=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    examples = my_drives() + school_drives()
    mine, taken = sum(e[4] == "me" for e in examples), sum(e[4] == "takeover" for e in examples)
    print(f"pictures: {mine} of my driving, {taken} from takeovers, {len(examples) - mine - taken} from lane school")
    if len(examples) < 500:
        print("not enough pictures yet:", len(examples))
        return None
    names = [e[0] for e in examples]
    speeds = torch.tensor([e[1] for e in examples], dtype=torch.float32)
    commands = torch.tensor([e[2] for e in examples])
    is_lane = torch.tensor([e[4] == "lane" for e in examples])
    paths = torch.zeros(len(examples), len(TIMES), 2)
    lanes = torch.zeros(len(examples), 8, 2)
    for i, e in enumerate(examples):
        (lanes if e[4] == "lane" else paths)[i] = torch.from_numpy(np.asarray(e[3], dtype=np.float32))
    gaps = torch.tensor([e[6] for e in examples], dtype=torch.float32)
    there = (gaps < FAR).float()
    kinds = np.array([("lane turn" if abs(e[3][4][1]) > 2 else "lane") if e[4] == "lane" else kind_of(e[1], e[3]) for e in examples])

    picker = np.random.default_rng(0)
    is_test = np.array([is_test_block(e[5]) for e in examples])
    learn, test = np.where(~is_test)[0], np.where(is_test)[0]
    if len(test) > 4000:
        test = test[::int(np.ceil(len(test) / 4000))]     # deterministic subsample
    print(f"training on {len(learn)} pictures, testing on {len(test)} ({int((~is_lane[test]).sum())} of them my driving):",
          ", ".join(f"{k} {(kinds == k).sum()}" for k in sorted(set(kinds))))
    print(f"with a car close ahead: {int(there[:, 0].sum())}, with a red light ahead: {int(there[:, 1].sum())}")

    groups = np.array([f"{k}{int(a)}{int(b)}" for k, (a, b) in zip(kinds, there.tolist())])
    counts = {g: max((groups[learn] == g).sum(), 1) for g in set(groups)}
    chance = np.array([counts[g] ** -0.5 for g in groups[learn]])
    chance *= np.array([4.0 if examples[i][4] == "takeover" else 1.0 for i in learn])     # takeovers fix its own mistakes
    school = is_lane[learn].numpy()
    if school.any() and not school.all():      # 50/50 lane school vs. my driving
        chance[school] *= 0.5 / chance[school].sum()
        chance[~school] *= 0.5 / chance[~school].sum()
    chance /= chance.sum()

    brain = Brain(ready_made=not scratch).to(device)
    warm = os.path.exists(MODELS / "brain.pt") and not fresh
    if warm:
        brain.load_state_dict(torch.load(MODELS / "brain.pt", map_location=device))
        print("continuing from the last models/brain.pt")
    # lower LR when fine-tuning, to avoid forgetting
    top = 3e-5 if warm else 3e-4
    optimizer = torch.optim.AdamW(brain.parameters(), lr=top, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=top, total_steps=rounds * steps,
                                               pct_start=0.05 if warm else 0.3)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    pool = ThreadPoolExecutor(8)
    ahead = ThreadPoolExecutor(2)

    def get(pick):
        return torch.from_numpy(np.stack(list(pool.map(load_picture, [names[i] for i in pick]))))

    def check():
        """Per-example path error (m) and detections on the test set."""
        brain.eval()
        guesses, notices = [], []
        with torch.no_grad():
            for i in range(0, len(test), 128):
                pick = test[i:i + 128]
                path, notice = brain(get(pick).to(device), speeds[pick].to(device), commands[pick].to(device))
                guesses.append(path.float().cpu())
                notices.append(notice.float().cpu())
        guesses = torch.cat(guesses)
        right = torch.where(is_lane[test][:, None, None], on_lane(guesses, lanes[test]), paths[test])
        miss = (guesses - right).norm(dim=2).mean(1).numpy()
        seen = torch.cat(notices)[:, [0, 2]] > 0
        return miss, seen

    best = 999
    keep = None
    improved = False
    if warm:     # baseline: brain.pt is only overwritten by a round that beats it
        miss, seen = check()
        best, keep = float(miss.mean()), (miss, seen)
        print(f"  before training: misses by {best:.2f} meters")

    for number in range(rounds):
        began = time.time()
        brain.train()
        picks = picker.choice(learn, (steps, BATCH), p=chance)
        waiting = [ahead.submit(get, p) for p in picks[:4]]
        for i in range(steps):
            view = waiting.pop(0).result().to(device).float()
            if i + 4 < steps:
                waiting.append(ahead.submit(get, picks[i + 4]))
            pick = torch.from_numpy(picks[i])
            bright = torch.empty(BATCH, 1, 1, 1, device=device).uniform_(0.7, 1.3)
            view = (view * bright).clamp(0, 255)
            speed = speeds[pick].to(device)
            speed = (speed + torch.randn_like(speed) * 0.5).clamp(min=0)
            with torch.autocast(device, enabled=device == "cuda"):
                path, notice = brain(view, speed, commands[pick].to(device))
            path, notice = path.float(), notice.float()
            real, far = there[pick].to(device), (gaps[pick] / FAR).clamp(0, 1).to(device)
            lane = is_lane[pick].to(device)[:, None, None]
            right = torch.where(lane, on_lane(path.detach(), lanes[pick].to(device)), paths[pick].to(device))
            drive_loss = F.smooth_l1_loss(path, right)
            see_loss = F.binary_cross_entropy_with_logits(notice[:, [0, 2]], real)
            far_loss = (F.smooth_l1_loss(notice[:, [1, 3]], far, reduction="none") * real).sum() / real.sum().clamp(min=1)
            loss = drive_loss + 0.5 * see_loss + far_loss
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(brain.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            plan.step()

        miss, seen = check()
        note = ""
        if miss.mean() < best:
            best = float(miss.mean())
            torch.save(brain.state_dict(), MODELS / "brain.pt")
            keep = (miss, seen)
            improved = True
            note = "  saved"
        print(f"  round {number + 1}: misses by {miss.mean():.2f} meters ({time.time() - began:.0f}s){note}")
    pool.shutdown()
    ahead.shutdown()
    if not improved:
        print("  no round beat the old models/brain.pt, so it was kept as it was")
    miss, seen = keep
    for kind in sorted(set(kinds[test])):
        print(f"  {kind}: {miss[kinds[test] == kind].mean():.2f} meters")
    # detection metrics on my driving only (lane school has no traffic and holds lights green)
    mine_test = ~is_lane[test]
    for n, what in enumerate(["cars ahead", "red lights"]):
        real = there[test][:, n] > 0
        found = seen[:, n]
        real_mine, clear_mine = real & mine_test, ~real & mine_test
        if real_mine.any() and clear_mine.any():
            print(f"  {what}: spots {100 * found[real_mine].float().mean():.0f}% of them ({int(real_mine.sum())} tested), "
                  f"false alarms {100 * found[clear_mine].float().mean():.0f}% of the time ({int(clear_mine.sum())} tested)")
    return best

if __name__ == "__main__":
    train(fresh="--fresh" in sys.argv, scratch="--scratch" in sys.argv)