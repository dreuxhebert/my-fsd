"""Trains the coach by reinforcement learning, using PPO written out by hand.

python -m coach.coach_train                          30 minutes, 1 CARLA (a first check)
python -m coach.coach_train --hours 8 --servers 4    overnight with 4 CARLAs
python -m coach.coach_train --show                   also shows what the first CARLA's coach sees
python -m coach.coach_train --fresh                  start over instead of continuing from coach.pt

It starts its own CARLAs (no window, no graphics) on ports 2000, 2010, 2020 ... Close cockpit.py first.
Never trains in Town05, so the exam stays fair.

How PPO works, in one round:
  1. Collect: every CARLA drives STEPS steps with the current coach. For each step, save what it saw,
     what it chose, how likely that choice was, the reward, and the coach's own guess of how good things looked.
  2. Judge: for each step, work out the "advantage": did things turn out better or worse than the coach
     guessed? (rewards that followed, counting soon ones more than far-off ones)
  3. Learn: make choices with a good advantage more likely and bad ones less likely. "Proximal" means
     it's only allowed to change each choice's chance a little (CLIP) per round, so one lucky
     round can't wreck what it already knows.
"""
import csv
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, deque
import numpy as np
import torch
from coach.coach_model import Coach, choices, to_controls
from coach.coach_view import CHANNELS, SIZE, picture
from coach.coach_env import worker
from paths import MODELS, LOGS

TOWNS = ["Town10HD", "Town03", "Town01", "Town02"]    # never Town05, that's the exam
STEPS = 512          # steps per CARLA per round
EPOCHS = 10          # passes over each round's data
BATCH = 256
LEARNING_RATE = 1e-4
GAMMA = 0.99         # how much a reward 1 step later counts (0.99 = about the next 10 seconds matter)
LAMBDA = 0.9
CLIP = 0.2           # each choice's chance can change at most 20% per round
ENTROPY = 0.01       # small bonus for keeping some variety, so it keeps exploring
VALUE = 0.5
MAX_GRAD = 0.5
TARGET_KL = 0.03     # stop a round's learning early if the coach is changing too much


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def grid(obs, towns, steps):
    """Every CARLA's view side by side (2 across), each with its town name, for watching or filming."""
    import cv2
    tiles = []
    for (view, _), town in zip(obs, towns):
        tile = picture(view, scale=3)
        cv2.putText(tile, town, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles.append(tile)
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)] if len(tiles) > 1 else tiles
    board = np.vstack(rows)
    cv2.putText(board, f"{steps * 0.1 / 3600:.1f} hours of driving practice", (10, board.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return board


def main():
    servers = arg("--servers", 1)
    hours = arg("--hours", 0.5)
    show = "--show" in sys.argv
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------- start the CARLAs ----------
    pipes, towns = [], []
    for i in range(servers):
        mine, theirs = mp.Pipe()
        town = TOWNS[i % len(TOWNS)]
        mp.Process(target=worker, args=(theirs, 2000 + 10 * i, 8000 + 10 * i, town, i), daemon=True).start()
        pipes.append(mine)
        towns.append(town)
        print(f"CARLA {i + 1}: {town} on port {2000 + 10 * i}")
    obs = []
    for pipe in pipes:
        _, o = pipe.recv()
        obs.append(o)
    print("all CARLAs ready\n")

    # ---------- the coach ----------
    coach = Coach().to(device)
    optimizer = torch.optim.Adam(coach.parameters(), lr=LEARNING_RATE, eps=1e-5)
    total, best, rounds = 0, -1e9, 0
    if os.path.exists(MODELS / "coach.pt") and "--fresh" not in sys.argv:
        saved = torch.load(MODELS / "coach.pt", map_location=device)
        coach.load_state_dict(saved["coach"])
        optimizer.load_state_dict(saved["optimizer"])
        total, best, rounds = saved["steps"], saved["best"], saved["rounds"]
        print(f"continuing from models/coach.pt: {total} steps so far ({total * 0.1 / 3600:.1f} hours of driving)")
        if "--reset-best" in sys.argv:
            best = -1e9
            print("best score reset (the scoring rules changed)")

    n = len(pipes)
    views = np.zeros((STEPS, n, CHANNELS, SIZE, SIZE), np.uint8)
    numbers = np.zeros((STEPS, n, 5), np.float32)
    samples = np.zeros((STEPS, n, 2), np.float32)
    old_chance = np.zeros((STEPS, n), np.float32)
    guesses = np.zeros((STEPS, n), np.float32)
    rewards = np.zeros((STEPS, n), np.float32)
    dones = np.zeros((STEPS, n), np.float32)
    running = np.zeros(n)
    recent = deque(maxlen=50)
    if show:
        import cv2

    def batch(o_list):
        v = torch.from_numpy(np.stack([o[0] for o in o_list])).to(device)
        m = torch.from_numpy(np.stack([o[1] for o in o_list])).to(device)
        return v, m

    began = time.time()
    try:
        while time.time() - began < hours * 3600:
            round_began = time.time()
            ends = Counter()

            # 1. collect
            coach.eval()
            for t in range(STEPS):
                v, m = batch(obs)
                with torch.no_grad():
                    ab, guess = coach(v, m)
                    dist = choices(ab)
                    sample = dist.sample().clamp(1e-4, 1 - 1e-4)
                    chance = dist.log_prob(sample).sum(-1)
                controls = to_controls(sample).cpu().numpy()
                for i, pipe in enumerate(pipes):
                    pipe.send(("step", controls[i]))
                for i, pipe in enumerate(pipes):
                    kind, data = pipe.recv()
                    if kind == "ready":                       # its CARLA crashed and restarted
                        new, reward, done, info = data, 0.0, True, {"end": "CARLA restarted", "meters": 0}
                    else:
                        new, reward, done, info = data
                    views[t, i], numbers[t, i] = obs[i]
                    rewards[t, i], dones[t, i] = reward, done
                    running[i] += reward
                    if done:
                        recent.append((running[i], info.get("meters", 0), info["end"]))
                        ends[info["end"]] += 1
                        running[i] = 0
                    obs[i] = new
                samples[t] = sample.cpu().numpy()
                old_chance[t] = chance.cpu().numpy()
                guesses[t] = guess.cpu().numpy()
                if show and t % 2 == 0:             # every other step is plenty for watching
                    cv2.imshow("what the coach sees", grid(obs, towns, total + (t + 1) * n))
                    cv2.waitKey(1)

            # 2. judge: advantage = how much better things went than the coach guessed
            with torch.no_grad():
                last_guess = coach(*batch(obs))[1].cpu().numpy()
            advantage = np.zeros_like(rewards)
            carry = np.zeros(n, np.float32)
            for t in reversed(range(STEPS)):
                next_guess = last_guess if t == STEPS - 1 else guesses[t + 1]
                going = 1.0 - dones[t]
                surprise = rewards[t] + GAMMA * next_guess * going - guesses[t]
                carry = surprise + GAMMA * LAMBDA * going * carry
                advantage[t] = carry
            targets = advantage + guesses

            # 3. learn
            coach.train()
            flat = lambda a: a.reshape(STEPS * n, *a.shape[2:])
            f_views, f_numbers, f_samples = flat(views), flat(numbers), flat(samples)
            f_old, f_adv, f_targets = flat(old_chance), flat(advantage), flat(targets)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
            change = 0.0
            for epoch in range(EPOCHS):
                order = np.random.permutation(STEPS * n)
                changes = []
                for start in range(0, len(order), BATCH):
                    pick = order[start:start + BATCH]
                    v = torch.from_numpy(f_views[pick]).to(device)
                    m = torch.from_numpy(f_numbers[pick]).to(device)
                    s = torch.from_numpy(f_samples[pick]).to(device)
                    old = torch.from_numpy(f_old[pick]).to(device)
                    adv = torch.from_numpy(f_adv[pick]).to(device)
                    target = torch.from_numpy(f_targets[pick]).to(device)
                    ab, guess = coach(v, m)
                    dist = choices(ab)
                    new = dist.log_prob(s).sum(-1)
                    ratio = torch.exp(new - old)               # how much more (or less) likely this choice is now
                    policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv).mean()
                    value_loss = ((guess - target) ** 2).mean()
                    variety = dist.entropy().sum(-1).mean()
                    loss = policy_loss + VALUE * value_loss - ENTROPY * variety
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(coach.parameters(), MAX_GRAD)
                    optimizer.step()
                    with torch.no_grad():
                        changes.append(float(((ratio - 1) - torch.log(ratio)).mean()))
                change = float(np.mean(changes))
                if change > TARGET_KL:
                    break

            # report and save
            total += STEPS * n
            rounds += 1
            speed = STEPS * n / (time.time() - round_began)
            line = f"round {rounds}: {total * 0.1 / 3600:.1f} h driven, {speed * 0.1:.0f}x real time"
            if recent:
                score = float(np.mean([r[0] for r in recent]))
                meters = float(np.mean([r[1] for r in recent]))
                line += f", last {len(recent)} episodes: score {score:.0f}, {meters:.0f} m before ending"
                if len(recent) >= 20 and score > best:
                    best = score
                    torch.save(coach.state_dict(), MODELS / "coach_best.pt")
                    line += "  BEST"
            print(line)
            if ends:
                print("   ended by: " + ", ".join(f"{k} {v}" for k, v in ends.most_common()))
            torch.save({"coach": coach.state_dict(), "optimizer": optimizer.state_dict(),
                        "steps": total, "best": best, "rounds": rounds}, MODELS / "coach.pt")
            new_file = not os.path.exists(LOGS / "coach_log.csv")
            with open(LOGS / "coach_log.csv", "a", newline="") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(["when", "round", "steps", "hours driven", "x real time", "score", "meters", "change"] +
                               ["crashed", "ran a red", "off route", "blocked", "time up"])
                w.writerow([time.strftime("%m-%d %H:%M"), rounds, total, round(total * 0.1 / 3600, 2), round(speed * 0.1),
                            round(score, 1) if recent else "", round(meters) if recent else "", round(change, 4)] +
                           [ends[k] for k in ["crashed", "ran a red", "off route", "blocked", "time up"]])
    finally:
        print("\nstopping, putting the CARLAs back to normal...")
        for pipe in pipes:
            try:
                pipe.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        time.sleep(3)
        if show:
            cv2.destroyAllWindows()
        print("saved models/coach.pt (latest)" + (" and models/coach_best.pt (best so far)" if os.path.exists(MODELS / "coach_best.pt") else ""))


if __name__ == "__main__":
    main()